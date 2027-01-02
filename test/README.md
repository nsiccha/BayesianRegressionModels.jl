# Running the tests

`rk_hsgp_cpp.jl` runs the pinned ReactiveKernels package's BRM acceptance
fixture against this checkout. It covers the four nonperiodic HSGP covariance
families with fitted and fixed domains, cumulative paths and a periodic control.
It compares compiled values and ordinary static-Enzyme gradients with native
Enzyme, reusing compiled libraries across three runtime sizes/settings and
checking repeated calls and unchanged inputs. Set `RK_CPP_ENZYME_PLUGIN` to
an LLVM 21 Enzyme plugin and provide `clang++-21` and `opt-21`; set
`RK_CPP_BOOST_INCLUDE` if Boost is outside the compiler's include path.
`BRM_CPP_HSGP_OUTPUT` optionally names a directory retaining generated code,
IR, libraries and compiler logs. Without the plugin the runtime check is
explicitly skipped. The shared fixture and ABI bridge live at
`benchmark/cpp_hsgp/` in the exact RK revision selected by `setup_env.jl`.

`rk_rw_cpp.jl` runs the corresponding `benchmark/cpp_rw/` fixture. It checks
`rw(week)` with a dense response and a Normal scale prior, and with a range
response and a restricted Normal prior. For each declaration, one library
handles 25 observations over four weeks, 61 over nine weeks, and either 10 or
1 observation in a single week (no innovations). At three positions per
case, the test compares compiled densities and gradients with native Enzyme,
repeats calls and checks that inputs stay unchanged.

Use the same C++ tools as above with an LLVM 21 plugin built from libEnzyme
`f9225657` or later for nested row indices. The walk fixture also accepts
`RK_CPP_ENZYME_CLANG` and `RK_CPP_ENZYME_OPT` to select the tools.
Set `BRM_CPP_RW_OUTPUT` to retain generated code, IR, libraries and logs.
Without `RK_CPP_ENZYME_PLUGIN`, the test skips compiled execution.

`rk_rw_data.jl` checks the preparation that runs before the sampler. It
exports the complete C++ data entry and generates the R and WebAssembly
bindings together with the sampler. It checks Julia's preparation and log
density for one week, tied weeks and unsorted weeks with gaps. It needs
no external compiler.

`rk_cpp_data.jl` checks the `RKBRMI` first-fit C++ data entry surface
(`entry_data(rk; derived=false)`, `entry_kernel(rk; want=:data)`,
`cpp_entry(rk; want=:data)`, and `cpp_source(rk; want=:data)`): declaration-only
inputs for ordinary and multi-membership groups, group codes across label sets
in compiled C++17, the HSGP + RW + vector-parameter toy model (native and compiled C++17
end-to-end against `:sampler` across changed sizes and kernels), single-output
and zero-output models, broader BRM constructs (computed vector/matrix extents,
fixed HSGP `domain` + `anchor` + `rows` mask, Matérn spectrum), `replay=true`,
runtime validation, and loud refusals on unsupported host-only constructs.

`julia --project=test test/rk_cpp_cells.jl "C++ keyed new-group draws"`
compiles the public new-population query for a correlated intercept and slope.
It compares one C++ entry across counts, seeds and nonconsecutive draw
positions with Julia's batch draws and a saved fit's scalar kernel. It also
generates the WebAssembly bindings. A C++17 compiler and Eigen are needed for
the numerical comparison.

`rk_cpp_cells.jl` also checks the C++ entries of RKBRMI models, on several data
sets per model:
- plate cells holding a simplex (`theta ~ Dirichlet(K, a)`,
  `theta ~ Dirichlet(alpha)`, or `Dirichlet(K, a)` with a sampled `a`), or
  shares, with or without a lower bound;
- shares observed through `y[i] .~ Normal.(T[obs[i]], sigma)` with unequal
  observation counts. RKPPL 0.2.80 derives the outer indices `eachindex(y)`
  in the data entry, not cumulative observation counts;
- `factor(f)` columns of text, categorical and integer labels, and a
  factor fit's data-free and data-bound replays;
- grouped reads `x[rows[i]]` with `rows = groups(group => cells)`, with and
  without `order=`, over integer labels, and
  `rw(t; order = 2, sum_to_zero = true)`;
- the completions `mi(x) .~ …` and `mi(x)::shares(total, rows) .~ …`, with and
  without a lower bound per row, in both completion modes. These need
  ReactiveKernelsPPL 0.2.112 to bind captured functions in the entries.

The checks:
- One `want = :data` and one `want = :sampler` source serve every data set,
  and the entry kernel equals the sampler query.
- Compiled with a C++17 compiler, the data entry gives the tables native
  binding gives, and the sampler gives the native log density on them.
- A shares cell whose law argument has the wrong length is the compiled
  sampler's status 1, and a grouped column whose length differs from its
  grouping column's a nonzero status of the compiled data entry.

Without a compiler the compiled checks skip. Boost.Math's headers, which the
laws' special functions need, come from `boost_jll`; `RK_CPP_BOOST_INCLUDE` names
another folder, and one without the headers is an error (`cpp_boost.jl`). Eigen's
headers, which a design matrix's product includes, come from `Eigen_jll`.

Run `julia --project=test test/setup_env.jl` once, then run a set of files in
one process:

```sh
julia --project=test test/run.jl rk_law_overlay rk_law_checkpoints changelog
```

A test that asks for JAX, C++ or JavaScript code loads the back end that writes
it: `ReactiveKernelsJAX` for `jax_source`, `ReactiveKernelsCpp` for `cpp_source`,
`cpp_entry` and the bindings, `ReactiveKernelsJS` for `js_source` and `js_run`.
`entry_data`, `entry_kernel`, `entry_signature` and `rk_new_population_query` need
`ReactiveKernelsCpp` too, also when the kernel runs in Julia.
`setup_env.jl` takes them from the pinned ReactiveKernels checkout.

Each file runs in a fresh module of its own, but BRM, ReactiveKernels, Enzyme
and the other shared packages load and compile once for the whole set. Running
each file as its own `julia --project=test test/<file>.jl` compiles them again
for every file. A failing file is reported and the run goes on; the process
exits 1 if any file failed, after a timed PASS/FAIL line per file. Within a file
the `@stestset` blocks after a failed one still run, until three have failed; set
`JULIA_TEST_FAILFAST=true` to stop at the first failed check, for example when a
run only has to show that a new set fails on the old code. As each file
starts and ends, a line such as `TEST_FILE passed test/changelog.jl 12.0 s` goes
out, so a stopped run still shows which files had ended. The packages that every
chosen file imports before its first test load ahead of the first file, whose
time then holds its own tests only. `run_check.jl` checks the runner on toy files.

All modules in one file share its count of matching `@stestset` blocks and
its list of failures. A failed set in a nested module makes the file fail
even if later sets pass. Each attempt starts with a fresh count and list.
Use the matching `testset_filter.jl` with the runner. A file that declares
selectable sets and sends no report fails.

To run one part of a file, name its `@stestset` blocks after a colon.
`"rk_fitted_state:a design binds,smooth"` runs that file's sets whose names
contain either text. The comma-separated names in `BRM_TEST_FILTER` add to
each file's filters. If nothing matches, the file fails when named with a
filter and is skipped when only the environment supplied filters. Files
without `@stestset` ignore the environment filter and run whole.

Immediately before each timed pass or failure, the runner prints
`TEST_FILE scope <path> full` for a whole-file attempt or
`TEST_FILE scope <path> partial` when filters were active. Only whole-file
timings inform time-limit warnings. Skipped files have no timing or scope.
If a file fails before the runner can tell whether a filter applied, the
runner reports the failure and time without a scope.

The
`test/<file>.jl` commands below still run one file alone. Use that, or a
second `test/run.jl` process, for a file that checks a weak dependency being
absent (StanBlocks, for example) once an earlier file has loaded it, or that
measures its own process.

Verify a change by running each affected file once on the commit you hand in.
A warm `kb-julia-session` that loaded that commit and applied no source edit
counts: its results stand for the commit, and a fresh-process rerun repeats
them. After a source fix, rerun only the files the fix can affect.

### Running groups on GitHub

Choose only the affected files under `[groups]` in [groups.toml](groups.toml).
The **Test a commit** workflow takes group names and individual filenames
joined by `+`. Once the workflow is on the default branch and the KB supports
file selection, for example, run

```sh
kb-ci-test cpp+adaptive_centering.jl+rk_fitted_state.jl
```

This runs every file in `cpp` and just the two other files named. Use the
basename with `.jl`. A blank request, unknown name, repeated file (including
overlap with a group), host test or helper stops the plan before model jobs
start. A push alone supplies no selection. Only an explicit `all` requests
the entire GitHub suite.

For `all`, the planner leaves out a separate run of a script that a test
with the same environment and thread count already includes in full.
It recognizes top-level `include("file.jl")` and
`include(joinpath(@__DIR__, "file.jl"))`. Conditional or partial includes
leave the script in the plan. A named file or group always runs as requested.
If several tests include the same script, each still runs its own include.

Groups with the same environment and thread count share machines, aiming
for about 150 minutes of tests per job. Each group runs its selected files
in the listed order in a fresh Julia process. A failed process leaves the
other groups running and makes the job fail at the end. GitHub runs at most
ten jobs at a time and queues any further jobs.

Within a single-thread `models` job, [the runner](../.github/ci/run_batches.py)
can run two independent batches at once. It starts the longest measured
batches first and gives the next one to the first free worker. All other
batches run alone. Each process has its own temporary build directory.
Concurrent logs appear one complete batch at a time as processes finish.
The runner checks the queued files, starts, whole-file scopes and timed
results in order, even after a process fails. A missing, extra, repeated
or unsuccessful file result fails the job.

The [measurements](../.github/ci/parallel.tsv) list only reviewed batches.
Each row gives the Actions job ID, process elapsed seconds, peak resident
memory rounded up to MiB and the exact files in order. A different subset
or an expanded group runs alone. Use the `TEST_PROCESS` line from a
single-thread model run when adding a row. Check that the files and their
helpers have no timing assertions, nested Julia launches or shared writes.
Remove the row if those assumptions or the workload change. Keep the
per-process peak within 4,352 MiB, close to the largest process in the
[comparison](https://github.com/nsiccha/BayesianRegressionModels.jl/actions/runs/52622940807).
Pairing initially requires 4 GiB available beyond the two largest peaks.
Each later pairing reserves the same margin and both peaks, crediting
only the running worker's already resident anonymous memory.
The runner stops paired tests if available memory falls below 2 GiB.
Check the scheduler locally with `python3 -B .github/ci/test_run_batches.py`
(Python 3.11 or newer).

To inspect the jobs without submitting, run this from the repository root.

```sh
julia --project=@stdlib -e 'include("test/groups.jl")
    foreach(println, TestGroups.plan(TestGroups.read_groups(), only(ARGS)))' \
    cpp+adaptive_centering.jl+rk_fitted_state.jl
```

To check the list locally, run `julia --project=@stdlib test/groups_check.jl`.
To run one group in a prepared environment, use e.g.
`julia --project=test test/run_group.jl cpp`. Unset `BRM_TEST_FILTER` first.
Check `[threads]` and `[environment]` for extra requirements. For JAX,
set `RK_JAX_PYTHON` to the interpreter with the pinned JAX fork. GitHub sets up
the requested tools and verifies the repaired Julia 1.10.12 image and
loaded Enzyme libraries before model tests. Check the per-file summaries
for broken or skipped checks before counting a result.

When adding a Julia file to this directory, list it exactly once. The local
`test/run.jl` checks the requested files before starting any of them. Put a
standalone test in a group with the same requirements, or under `[host]`
with the reason it needs a separate run. Put fixtures, workers and shared
helpers under `[support]`. A run of `all` leaves the host list to be run
separately. For a test that relies on an unloaded extension, use a group
of its own. Only add a file to `[seconds]` after a successful whole-file
run on GitHub with no filters or skips. The planner uses these times to
balance jobs. For other files it estimates an allowance from source size.

### Test environment and individual files

The bootstrap also selects WarmupHMC's DocStringExtensions 0.10 source
closure. OptimizationBase and OptimizationOptimJL come from the same pinned
Optimization repository; the umbrella Optimization package is not developed.
The pinned LinearSolve repair admits that same DocStringExtensions version
for SciMLSensitivity, which the RK example inventory brings into this environment.
All source revisions are mirrored in `test/Project.toml` for newer Julia
versions and resolved together by `setup_env.jl` on Julia 1.10.

`model_comprehensions.jl` checks comprehensions and generators in model-scope
value expressions on RKBRMI: the reported lower-triangular fill, a generator,
a typed comprehension, a comprehension in a likelihood argument, one a data
matrix contracts with, a generator passed to a caller-defined function, a
filter, a module constant (`pi`) and a nested `for` comprehension. It compares
each density with a plain-Julia oracle and each native Enzyme reverse gradient
with finite differences. It also compares the fill with the same model through
a caller-defined function, checks that iteration names hide a data column and
a model value of the same name, and checks that SBBRMI refuses the comprehension
by name. The caller-defined `sum_of` case exercises Enzyme's
`union_return_null_box` repair for the unboxed union returned by Julia's
generator reduction. The nested case requires Enzyme's `reverse_phi_anything_bytes`
repair for `collect` of a flattened generator.

`field_access.jl` checks that a bare index in `state[:, 1]` leaves the range
in `x[1:3]` intact. It checks the builder's columns, the bound range, the
printed model and the compiled Stan density and gradient. `rk_range_colon_reads.jl`
checks both axes, including replay with changed range endpoints.

`normal_cdf_location_scale.jl` compares the density and gradient on each
backend with Julia for StatsFuns' three-argument `normcdf` and `norminvcdf`
in model expressions and plate cells. It also checks zero and negative scales.

`vector_literals.jl` checks that a list `[a, b]` of vectors in a model-scope
value holds the vectors, as in Julia. It covers `reduce(vcat, …)`, `reduce(hcat, …)`,
`stack`, `sum`, an indexed list, data columns alone and formula predictors.
RKBRMI's density and gradient are compared with plain Julia, and SBBRMI must
refuse each list by name when it is built. It checks the same distinction
inside a `@plate` cell, lists of computed numbers passed to a dotted law,
`vcat(a, b)`, a list per row (`vcat.`), and that a mixture's law says whether
its rows share their weights, on both backends where both run the form. A
fitted state with the program BRM 0.3.0 exported must replay when its list
holds numbers and be refused when it holds vectors.

`rk_nested_column_calls.jl` checks that a dotted call over two or more data
columns nested in a model value, as in `m = v[1] .* hypot.(loc, x)` or a
caller-defined `g3.(loc, scale, x)`, gives one number per row on RKBRMI. It
compares the density and gradient with plain Julia, beside the same call with
one sampled argument. ReactiveKernelsPPL 0.2.32 restored the row axis.

`cell_matrix_functions.jl` compares a `@plate` cell's matrix exponential and
matrix powers with plain Julia on the compiled Stan model, and the power on
RKBRMI with its gradient. It checks that SBBRMI refuses the whole-array calls
Stan does not have, that RKBRMI refuses those it has no derivative for, and
that a `@scan` block and a pruned cell are read the same way.

```sh
julia --project=test test/cell_matrix_functions.jl
```

`prior_entrywise.jl` compares the laws of declared vectors and matrices with
plain Julia: the dotted product, quotient, power and functions beside the matrix
product and the matrix power. It checks the compiled Stan model, and RKBRMI with
its gradient for the laws RKBRMI takes: those of declared arrays alone and of
data alone.

```sh
julia --project=test test/prior_entrywise.jl
```

`julia_generator_scope.jl` checks that comma-separated ranges read the
enclosing scope while a second `for` reads the first loop's variables.
It compares the input names and likelihoods before and after renaming an
iterator, including a plate that reads both a vector and its current entry.
A plate cell that sums a model matrix and vector over lags, at positions its
index computes, must prepare under strict type stability and match a plain
Julia density and its finite-difference gradient under Enzyme Reverse. Run it with
`model_comprehensions.jl`; "only bodies and filters" builds no model.

`prediction_trace_reuse.jl` counts Stan traces in draw transport and population
projection: one lazy trace per model or plan, none for stored descriptors.
It checks mixed input types, ordinary and smooth effects, record members,
total coefficients, generated targets and seeded centered resampling with
unbounded and bounded scales.

`stan_rejection_scale_overflow.jl` checks that an SBBRMI Stan target answers
`-Inf`, with a `NaN`-filled gradient, where Stan's samplers reject a proposal:
a scalar noise scale and a group scale whose `exp` overflows before their Gamma
priors. It checks both `nan_on_error` modes and BRM's adaptive-centering
wrapper, and that ordinary points keep BridgeStan's values and finite-difference
gradients. A small `AR1Normal` panel with a `cdar` term checks a saturated
persistence (`atanh(phi)` at ±30) and overflowing Exponential group and `cdar`
scales, while ±19 and a group log-scale of -750 stay finite. It needs the pinned BridgeStan dogfood line
(`BridgeStan.StanDomainError`).

`summarize_draws.jl` checks the TreeArrays-backed matrix summary API with
synthetic draws: row fields, Float64 statistics, equal-tailed quantiles,
shortest-interval counts and ties, validation and read-only input behavior.
`summary_loading.jl` runs alone to check the error before `using TreeArrays`
and a successful summary after loading it. `plotting_diagnostics.jl` exercises
the conditional plots with both TreeArrays and AlgebraOfVega loaded.
`adaptive_softplus.jl` checks coordinate values and Enzyme first derivatives
for simplex shares (Stan's transform on both backends), unit and bounded
scales, and CAR shares;
`adaptive_hsgp_scale_floor.jl` covers the smooth HSGP coordinate floor.

`rk_fitted_state_collections.jl` checks data-free replay of record components
whose formulas read each member's own covariates, including observations that
select rows of a returned vector. Serialized states reopen with changed ragged
data and record order; their values, densities and gradients match live replay.
Independent Normal-density oracles, further replay, design binding and state
re-export check that reconstruction retains both collection and observation
metadata.

`rk_fitted_state_collection_groups.jl` checks member-local grouping levels and
centering with both scalar and vector member returns. Serialized states replay
changed rows and reordered records with the same values, densities and gradients
as live replay, retain fitted summaries without training inputs, and export
again. An independent density oracle checks the scalar grouped model, and a
smooth-term case checks member-local fitted domains.

`rk_fitted_state_smooth_terms.jl` checks that a fitted state exported before
0.2.441 from a model with smooth terms replays on this BRM, which writes such
terms differently (a one-term predictor's name on its draw, two statements and
one fitted value per `hsgp` term, settings as inputs of their own, one graph
for any number of axes). `fitted_state_programs/smooth_terms_0.2.424.jls` holds
complete exports of fourteen models from BRM 0.2.424: automatic and fixed
domains over one to three axes, `orthogonal_to`, `rows=`, `anchor=`,
`extrapolate=:clamp`, a periodic basis, `by=` with a projection per level,
hyper-predicted scales, a coordinate field, repeats over the same axes and a
`t2` spline. Each replays; its converted state equals the state this BRM
exports from the same fit, value for value with types; the replay has the
fit's density on the training rows and the training fit's replay on new rows;
and it exports again as this BRM's state. A stored program that is neither
spelling's is refused. Regenerate the fixture by running the file against
0.2.424 with `--write-fixture`. Run
`julia --startup-file=no --project=test test/rk_fitted_state_smooth_terms.jl`.

`rk_fitted_state_undotted_laws.jl` checks that a stored fit still opens where a
new one is refused: a law without dots over a vector in a cell, with a computed
scale or a vector bound, and a scalar law over a list of vectors.
`fitted_state_programs/undotted_laws_0.3.160.jls` holds complete exports of the
four models from BRM 0.3.160. Each opens on the fit's rows and on others, with the
density and gradient of the formula written out or the inputs of the dotted model.
The file also replays Stan fits of these models, built as before the refusal, onto
their own rows and onto new groups. Regenerate the fixture by running
the file against 0.3.160 with `--write-fixture`. Run
`julia --startup-file=no --project=test test/rk_fitted_state_undotted_laws.jl`.

`rk_fitted_state_explicit_declaration.jl` checks data-free replay of 0.2.x
fitted states on explicit Julia-syntax 0.3 declarations and emitted programs:
directional AST matching of left-nested `+`/`*` chains, positional per-entry
bounds (`censored`, `truncated`, `restricted`, `interval_censored`, `coarsened`,
`Ordinal`), `Ref(...)`, `MixtureModel` `vcat.(...)` / typed vectors / tuples,
postfix `'`, resugared `@plate` cell bijections, `#generated` placeholders, and
inline `function ... end(...)` component calls (including component collections
and explicit 0.3 updates inside component bodies); emitted-program recognition
of n-ary `.+`/`.*` and pure/mixed `stan_add`/`stan_sub` cell kernels; bare
`vcat.` emission for varying mixture weights; density/bound-data parity;
re-export upgrade; and tamper/directionality refusals. Run
`julia --startup-file=no --project=test test/rk_fitted_state_explicit_declaration.jl`.

`rk_source_text.jl` checks `rkppl_source(rk)`, the program an `RKBRMI` runs as
source text. For a formula model with a smooth term and a value model with a
two-axis field, the text of the definitions and of the main block parses back
to the emitted program (a sum of three or more terms reads `a .+ b .+ c`,
which parses nested to the left where the emitter holds one call); each
definition sits under its docstring and is spelled `@rkppl` or
`ReactiveKernels.@kernel`; an authored docstring stands above its statement;
and the text has no `Core.@doc` call, no line marker and four columns per
level. The printer's own cases (a `do` block, one nested in a call, a
conditional value, an `if` with statement bodies, a `scan`, a multi-line
docstring with quotes, `$` and backslashes) print in the typed form and parse
back to themselves. Run
`julia --startup-file=no --project=test test/rk_source_text.jl`.

`wren_hsgp.jl` builds the full Wren reporting-rate declaration through RKBRMI
on independently simulated beta-binomial counts. Its six HSGPs retain all
1,696 basis weights across cell, cell-year and observation row axes, with a
cell random intercept and spatial fields orthogonal to the intercept.
The test checks that adaptive centring covers every
weight and cell effect, preserves the density with its Jacobian at zero,
one and mixed source controls, and gives the correct directional gradient.
The oracle reads the compiled spectral vectors and includes the documented
smooth scale floor used only by the coordinate map. Native differentiation
uses Enzyme Reverse. No observed bird data or sampling run is required.
Run `julia --startup-file=no --project=test test/wren_hsgp.jl`.

`sb_logit_calls.jl` checks that SBBRMI spells a deterministic `logit(x)` as
Stan's `logit` in a component member's body, at model scope and in a plate
cell, and that `stanc` accepts each program. Run
`julia --startup-file=no --project=test test/sb_logit_calls.jl`.

`string_ranef.jl` checks plain String random slopes in the Stan backend:
cell means and treatment contrasts, merged and uncorrelated blocks, shared
coefficient addresses, and frozen replay. It compares generated programs and
data with declared categorical columns and numeric indicators, and evaluates
BridgeStan densities and gradients for a Normal model and the reported grouped
AR1 model. Run `julia --startup-file=no --project=test test/string_ranef.jl`.

`rk_descriptor.jl` checks `brm_descriptor(rk::RKBRMI)`. A whole-series law
registered only through `_rk_observation_source!` (no `@lpxf` twin) makes the
Stan descriptor fail at transpile, while the RK descriptor of the same model
reads the backend's program: an id equal across builds, names and data values
of the same shape, and inputs equal to `rk_bound_data(rk)` with their columns.
On a model with a Stan form it agrees with the Stan descriptor on `columns` and
`formula` and reports the factor's generated level table and count. A non-centered
`mi` completion and another formula each change the id. Frozen replays keep
the fit's id, including when a response column is absent. On a grouped model
with String labels and a `center(x)` term, every
input has a column or a transform: the fit-role inputs copy `site` and `x`
(`transform = :fit`, the training columns on a frozen replay), and the
grouping's level table and row levels are `:computed`. A function component
that groups by its input names the caller's columns for its fit-role inputs.
What a component binds for itself (constants, a factor's level table and count, a
record member's level table) has the labels of the same values in the model, also
in a nested component.
Run it with
`julia --startup-file=no --project=test test/rk_descriptor.jl`.

`lazy_dependencies.jl` checks BRM's fitting-time weak dependencies
(`src/fitting_extensions.jl`: KLU, Krylov, KrylovKit, LimitedLDLFactorizations,
MCMCDiagnosticTools, MUMPS, SelectedInversion, SparseMatrixColorings). No code
in `src/` or `ext/` outside package X's own extension names X, read from the
parsed source so comments and strings do not count; each is a weak dependency
whose one-trigger extension defines every function BRM calls; and, in fresh
processes, `using BayesianRegressionModels` loads none of them, a call before
its package is loaded names it, and a call works once it is, also when it loads
during the call. A test that fits, or builds a `car` term, includes
`fitting_packages.jl`, which imports them. Run it with
`julia --startup-file=no --project=test test/lazy_dependencies.jl`.

That file also runs `fitting_dependency_diagnostics.jl`, an isolated loader-state
check of BRM's fitting fallback with tiny stand-in packages. It checks unloaded,
loaded-but-inactive, mixed, and all-loaded states: imports name only unloaded
packages, while inactive extensions suggest resolving the environment and
restarting Julia. Run this check alone without the numerical fitting stack with
`julia --startup-file=no --project=@stdlib test/fitting_dependency_diagnostics.jl`.

`hsgp_basis_js.jl` checks `StatisticalPreparation.hsgp_basis`:
- **Exactness.** It equals bit for bit an independent oracle, SB's per-axis
  `_brm_apply_hsgp` tensored in `CartesianIndices(k)` order. This covers one to
  three axes, `k` as an integer, vector or tuple, and a fixed `domain` or a
  data-derived `c`.
- **Type stability.** The keyword body's argument and local slots and return
  type are concrete on the domain, data and `by` paths. A negative control
  checks that the removed runtime-rank index array is still detected.
- **Errors.** Its argument errors name the axis and the count.
- **JavaScript.** With ReactiveKernels 0.1.289+ and Node on the PATH, a kernel
  that computes the basis, its spectral weights, its length-scale floors and a
  field through `ReactiveKernels.js_source` agrees with native `prepare` under
  `js_run`. This includes a moved slice and the errors native raises: a value
  outside the domain, axes of different lengths and `lo > hi`.

It also checks `StatisticalPreparation.hsgp_periodic_basis` and the spectral
weights:
- **Exactness.** One to three axes, integer and repeated values, `k` as an
  integer, vector or tuple and `period` scalar or per axis equal bit for bit an
  oracle evaluating each column's law entry by entry, the several-axis products
  in `CartesianIndices(2 .* k .+ 1)` order. `by` keeps `hsgp_basis`'s grouped
  layout.
- **Type stability.** Every shape, with and without `by`, infers a concrete
  result with concrete keyword-body slots. An empty axis, which a weights-only
  kernel calls for the harmonic indices, is one of the shapes.
- **Enzyme.** Native Enzyme reverse mode differentiates a weights-only and a
  field function through the basis, against central differences. The removed
  `hcat` splat failed there in Enzyme's run-time `iterate` rule.
- **Underflow.** Where `besselix(j, 1/rho^2)` underflows to zero (harmonics 71
  to 127 at `rho = 20`), `_brm_log_besselix` matches a 512-bit power-series
  oracle in value and, under Enzyme, in its closed-form derivative, including
  an order that needs the sum rescaled. Where `besselix` is normal it is exactly
  `log(besselix)`, and it is continuous at the switch. Every periodic weight
  function (both `hsgp_periodic_sqrt_spd` methods, both grouped methods,
  `_brm_hsgp_periodic_log_scale` and `brm_hsgp_periodic_sqrt_spd`) keeps
  finite weights and a finite Enzyme `d/drho` that matches central
  differences, for harmonics 0 to 127 at `rho` 20 and 58 (snag
  `hsgp-periodic-sq-692127c8`; the plain `log(besselix)` gave NaN). At
  `rho = 20` every weight is positive, the smallest about 1e-291; a weight
  below the smallest double is 0, with derivative 0.
- **Strict kernels.** Kernels with typed inputs that call the periodic and
  exp-quad bases with `hsgp_sqrt_spd`, `hsgp_matern_sqrt_spd`,
  `hsgp_grouped_sqrt_spd`, `hsgp_periodic_sqrt_spd`,
  `hsgp_periodic_grouped_sqrt_spd`, `hsgp_rho_floors` and
  `hsgp_periodic_rho_floor` prepare under `type_stability = :error`,
  `type_stability_level = :all` and match direct calls. A negative control
  checks that the removed `hcat` splat is still refused.

Run it with `julia --startup-file=no --project=test test/hsgp_basis_js.jl`.

`hsgp_cpp_source.jl` checks the one-axis `StatisticalPreparation` HSGP helpers
through ReactiveKernels' `cpp_source` and `jax_source` (snag
`emitted-portable-3220bdb9`):
- **Native values.** The rewritten helpers equal the expressions they replace
  bit for bit: `_brm_hsgp_all_isequal` is `allequal` (NaNs, signed zeros),
  `_brm_hsgp_center_deviation` the mean and `maximum(abs, x .- mean)`, the
  scalar- and vector-`rho` `hsgp_sqrt_spd` and the matrix
  `hsgp_periodic_sqrt_spd` their former broadcasts, and the fitted-axis errors
  keep their messages.
- **C++ entries.** Portable entries of kernels calling `hsgp_basis` (fixed
  domain, symmetric domain, data-derived interval), `hsgp_sqrt_spd`,
  `hsgp_matern_sqrt_spd` (orders 0.5 to 3.7, scalar and per-axis `rho`),
  `hsgp_periodic_basis`, its harmonics and `hsgp_periodic_sqrt_spd` (`besselix`
  underflow at `rho` 20 and 58) compile and agree with native `prepare` at
  rtol 1e-12, repeated and empty axes included; each argument error native
  raises is the matching portable status (1 or 10).
- **A program.** An `@rkppl` program with a data-only basis kernel and a
  weights kernel, as a consumer writes them, gives one C++ data entry and one
  density entry that serve every GP type; through C records they agree with
  native evaluation and a by-hand density. Its JAX module, run in Python,
  agrees in value and gradient (`BRM_JAX_REQUIRE=1` makes a missing
  `RK_JAX_PYTHON` a failure).

Run it with `julia --startup-file=no --project=test test/hsgp_cpp_source.jl`.

`rk_jax_inputs.jl` checks `rk_bound_data(rk, source)` on macro and runtime-source
models: scalar constants read by a ragged plate, ordinary scalar inputs, array
constants, untranslated data-only definitions, and frozen/fresh/data-free
replays. It checks exact module input names, read-only data, reuse of computed
values, native binding/checkpoint identity stability, and native/JAX densities
and gradients against independent formulas. Set `RK_JAX_PYTHON` to a Python with
JAX for the numerical module checks. Its last testset builds `constant(...)`
values a data-only assignment reads (scalar data fields, column moments, an
array, a `@plate` covariate) with both builders and checks that `prepare_data`
computes them (`UNTRANSLATED = {}`, no constant among the inputs), that native
densities equal the supplied-field twin's, and that a non-finite fit input is
refused in Python as natively. `rk_jax.jl` covers the broader module
contract, including retained plate vectors from one module on fitted and
replay data with different subject/visit counts, and `jax_module_driver.jl`
uses the same public accessor. The retained-vector check requires RK 0.1.231.

`rk_jax_member_inputs.jl` checks a record member whose data-only return
has different Julia and Python names. One JAX module runs on the original
records and on reordered records with a changed vector. Set `RK_JAX_PYTHON`
and `BRM_JAX_REQUIRE=1` to require eager and JIT comparisons with the native
log density and gradient.

`rk_collection_dirichlet.jl` checks a keyed record member that declares
`w ~ Dirichlet(entry.n, 1.0)`. With widths 2 and 2, 1 and 1, and 1 and 7, the
collection has `sum(n - 1)` coordinates, and each member's first share and the
sampler density equal those of separate single-simplex models. Members keep
their values by key when records reorder. With `RK_JAX_PYTHON` set, the JAX
export matches the native density and Enzyme reverse gradient.

`seal_density_dependence.jl` checks both grey-seal model forms against Vanko
et al. (2026): birth and pregnancy boundary identities, compiled gradients
against an independently integrated loss hazard, and a finite full-model start.
`seal_density_fit.jl` separately runs a short four-chain fitting check and
re-evaluates retained draws for finite densities and gradients. Its short fit
does not establish convergence or reproduce the paper's analysis.
`seal_joint_support.jl` checks both authored helper sets against the original
joint density, finite-difference coordinate Jacobians and native gradients
across four age counts. The test environment pins StanBlocks `c83e3c4e`
(0.2.57), which includes differentiable algebraic roots and native evaluation
of the data-only support bound during descriptor construction.

`rk_distribution_statistics.jl` checks native LogNormal moments and log tails:
constructor/callable identity, one-sided bounds, values against 512-bit
references, ordinary Enzyme Reverse gradients and printed-source replay.
`rk_distribution_graphs.jl` checks completion-law normalization, support,
mapped-family coverage and gradients. Run either with `julia --project=test
test/<file>.jl`; both accept testset substring filters. The test pin includes
RK 0.1.161's allocation fix for one-sided variance.

The moment benchmark writes timings, allocations and public emitted source
to an output directory. Run both shared and row-varying bounds, then audit
the shared case's placement before the observation loop:

```sh
julia --project=test research/distribution_graphs/hoisting.jl /tmp/brm-moments-shared
julia --project=test research/distribution_graphs/hoisting.jl /tmp/brm-moments-varying --varying-bound
julia --project=test research/distribution_graphs/audit_hoisting.jl /tmp/brm-moments-shared
```

`linear_predictor_entries.jl` checks that an entry of `linear_predictors(brmi)`
is a predictor address: `popcoefnames`, `predictors`, `grouping_factors`,
`dependencies` and `linear_predictor_op` give for the `(; name, link_lhs_fn)`
record what they give for its name, on a formula predictor, a linked one and a
declared parameter, and the documented `popcoefnames` scan needs no filtering.
It builds no backend; run it with `julia --startup-file=no --project=.
test/linear_predictor_entries.jl`.

`adaptive_factor_slopes.jl` compares factor-slope locations on RK and Stan
with independent within-group fits, including shifted and string levels,
different reference levels, missing levels and a model without an intercept.
It checks the control order, inverse and checkpoint compatibility for both
declared and learned order, with and without separate grouping means. It
compares full centering against compiled Stan predictions.
It compares the RK chart to the native locations for factor slopes and for
explicit indicator columns.
Pass a testset substring to the file or set `BRM_TEST_FILTER` in the shared runner.

`rk_replay_centering.jl` compares the adaptive-centring cells of a frozen
`RKBRMI` replay to those of a model fitted on the replay's rows, for numeric
and factor slopes, relevelled factors, two groupings, a walk and a
standardized column. It covers groups with few rows, groups the replay leaves
out or resamples, a walk's missing steps, a record component, a replay without
a response, with one row or without a fitted factor level, groupings that nest
only on its rows, a `cdar` level frame, the RK chart of each replay, and which
saved controls a replay accepts.

`adaptive_computed_columns.jl` checks adaptive centring of columns the model
body computes from data, on both backends, against within-group fits computed
in the test: groupings, covariates, factors, a text interaction, a constant
from the data, an R2D2 scale, a walk and a `cdar` level. It covers `RKBRMI`
and `SBBRMI` replays, record members, which saved controls a model accepts,
and how often an assignment is evaluated. It compiles no Stan model.

`rk_adaptive_centering.jl` checks `adaptive_centering_problem(rk, problem,
backend)` on RKBRMI random effects: the blocks name the RK layout's draws, scales
and correlation-factor coordinates; each cell is located on its population
coefficient, and a nested grouping on its parent's effect; the wrapped density,
Jacobian and native Reverse gradient match an independent map of the plain RK log
density (with central differences) at zero, one and random controls, for `||`,
correlated and nested blocks; and the blocks it does not build raise. At the
default start (`c = 0`) the wrapper's map, log density and gradient equal the
plain RK density's where a block's log scale is -750 (`exp` underflows to 0)
and that density is finite, for `||`, correlated, three-margin and nested
blocks, through BRM's own reverse passes and WarmupHMC's generic one (snag
`rkbrmi-adaptive-326587b2`). It also covers car and cdar fields, Student-t blocks,
known, bounded and stratified scales, multi-membership blocks, R2D2 scales and the
sparse Laplace target. The whole file took 18 to 25 minutes in recorded runs; it
accepts testset substring filters.

`rk_data_expression_scalars.jl` checks a numeric scalar data field read by an RKBRMI
data expression: offsets of many shapes, a coefficient's column, fitted transforms,
an interaction operand, a random slope, a data-only assignment, a component's
argument and model-value offsets. It compares an independent likelihood oracle and
compiled Stan (value and native Reverse gradient; one Stan model holds all the
offsets), replays the printed source, checks
that another value emits the same program, and covers frozen and data-free replay, a
design binder, replay without a response and the forms that stay refused. Each case is a
set of its own (`offset: …`, `composed: …`); the header names a quick part.
`runtime_numeric_settings.jl` checks that sizes and numeric settings are inputs of
the emitted programs (user principle `0ikeidi`): one Stan and one RK program across
a `gmrf` or `hsgp` setting, a data scalar a prior reads, a block's LKJ `eta`, a
factor's levels, a known scale and a known correlation, with one lowered program and `prepare_query`
type where RKPPL allows it and a literal as the positive control. One retained build
evaluates values A, B, A against an analytic density and gradient. It also checks
frozen and fresh replay and that checkpoint identities see a prior's numbers. The
`@test_broken` lines name the ReactiveKernels snags they wait on. About 15 minutes;
it accepts testset substring filters.

`rk_data_law_arguments.jl` checks RKBRMI formula responses whose law reads
data: a scalar data field, a `constant(...)` value, a plain alias and a per-row
column as a Normal scale, a censored Normal, a Student-t scale, a LogNormal scale
and a model-scope `gmrf` readout. It compares an independent likelihood oracle and
compiled Stan (value and native Reverse gradient, through the coordinate
transport), replays the printed source, checks that another value emits the same
program, that binding refuses an invalid value, and frozen `reprocess` of a
scalar field and of a constant. The further arguments of the other response
families are checked against the oracle and finite differences. A per-row `zi`
or Student-t `nu` outside its support is checked as a refusal, which BRM's
ReactiveKernelsPPL 0.1.105 compat floor guarantees. It accepts testset substring
filters.

`rk_beta_values.jl` checks `Beta` responses on RKBRMI whose shapes are
computed from model values: one shared concentration (sampled, literal, or
modeled with a log, logit or identity link), a probit mean, different
concentrations, shapes outside the mean and concentration form, and frequency
weights. It also checks that `mi(y)`
under `Normal`, `Gamma` and `Beta` scores only the observed rows. Full
normalized densities are compared with Distributions.jl and Enzyme reverse
gradients with central differences of that calculation, whichever route plans
the model.

`rk_value_weighted_observations.jl` checks formula-level `fweights` and
`weights` on RKBRMI responses whose law reads an assigned value: a Julia
reader's probability under `weighted(Bernoulli(p), fweights(n))` against
its `Binomial(n, p)` equivalent, power, frequency and censored Normal rows,
a predictor read through an assignment and a mixture with per-row component
weights. It compares normalized densities
and native Reverse gradients with independent oracles and compiled Stan,
checks printed-source replay, rebinding and value checks of a new design's
weights, and the refused analytic, `mi()` and invalid-weight cases. It
accepts testset substring filters.

`epidist_docs_page.jl` checks the delay model now retained in
`research/epidist/`: its source markers resolve, and its native declaration
produces a Stan pane that `stanc` accepts. The renewal page links the research
README. No sampling.

`censored_delays.jl` checks `primary_censored` and `double_interval_censored`
(epidist's marginal delay model). The closed-form primary-censored CDF and
survival of lognormal, gamma and Weibull delays are compared with an
independent 256-bit tanh-sinh quadrature of the convolution, including shapes
below one. It also checks upper-tail window probabilities, truncation, windows,
a shifted primary window and draws, and native Enzyme Reverse gradients. A
weighted `@brm` model on SBBRMI and RKBRMI is compared with the Julia law in
value and gradient for all three laws. The test also covers exact secondary
times and the row checks. Run it with `julia --project=test
test/censored_delays.jl`; about 3 minutes warm.

`censored_pmf_extremes.jl` checks tiny Gamma shapes with large scales,
huge finite Gamma shapes near their mean, invalid
transformed parameters for all three delay families, and an overflowing RK
trajectory. PMFs and delay densities must return nonfinite values instead of
throwing during value or Enzyme evaluation; ordinary gradients are compared
with central differences.

`offset_only_axes.jl` checks coefficient-free formulas on scalar plate and
component rows, fixed expressions, explicit gathers, changed-size replay and
in-cell consumers. It compares physical values, normalized densities and native
Reverse gradients with independent formulas and compiled Stan, and retains the
row-length and scalar-cell checks. It accepts testset substring filters.

`model_view_documentation.jl` checks authored Julia documentation in builder,
component and bound-model views, plus callable docs after binding. References
become formatted labels, ordinary URLs remain linked, doctest contents survive,
and source and documentation records stay unchanged. Nested sections keep
consecutive heading levels in Markdown and HTML. Two views with distinct IDs
share a page, with several docstrings headed "Usage" in each view. The test
checks that every HTML ID is unique, each local link reaches its own heading,
and the view ID leaves Markdown and plain text unchanged.

`heterogeneous_mixtures.jl` checks native mixtures of different full-real
scalar families and custom component graphs against independent normalized
densities and compiled Stan. It covers native Reverse, pointwise likelihood,
printed-source replay, changed data, extreme log scales, Stan membership and
predictive outputs, and measured shared/row work placement. It accepts testset
substring filters through `testset_filter.jl`; empty-data rebinding has its own
testset so other cases remain independently runnable.

`lkj_data_inputs.jl` checks data-supplied correlation dimensions and concentrations
at model scope and in reusable and nested BRM components, including two sizes
in one model, derived data, frozen constants and correlated groupings. It compares normalized
densities and native Reverse gradients with literal controls, an independent
two-dimensional law and compiled Stan, and checks source replay, physical
coordinate transport and invalid inputs. The bootstrap supplies RKPPL 0.1.97.

`plate_selected_collection.jl` checks selections of vector cells passed to
ordinary helpers. Reordered and repeated selections, collected and non-last
outputs, analytic densities and gradients, and prior draws retain the same
cell semantics across distinct producer and reader frames.

`gmrf_multiresolution.jl` checks the sparse spatial basis, normalized shared OU
prior and analytic derivatives, compressed read maps, and the original
213-read temporal-covariance regression. `gmrf_multiresolution_backends.jl`
checks Stan emission and native Reverse derivatives, physical coordinate
transport, strict cell locality, frozen replay, multiple fields, descriptions,
and stationary prior draws. Both are standalone scripts in the test environment.
The backend file accepts testset-name substrings as command-line filters.
`Primal coordinate` independently compares native values and central finite
differences with compiled Stan, including sampled LKJ channels. Archive-scale
operator and cost controls are in
[`research/irregular_read_gmrf`](../research/irregular_read_gmrf/README.md).

`plate_direct_outputs.jl` checks direct reads of complete cells from another
plate, including fixed-width vectors, collected and non-last outputs, and
observed or omitted responses. Square and non-square shapes compare compiled
Stan densities and gradients with analytic references; prior draws check the
same cell values. Scalar, ragged-vector and matrix cells supply shape controls.
Run it as a standalone script in the test environment.
`gmrf_stan_plate_outputs.jl` reads such cells beside a `gmrf` formula in one
plate cell, and compares the compiled density and gradient with a dense oracle.

`component_start_descriptors.jl` checks exact initial values in repeated and
nested components through the public descriptor, BridgeStan and coordinate
transport APIs. It covers independent scalars, unequal-length vectors, positive
scales and simplexes, and preserves unaddressed values and top-level starts.
Run it as a standalone script in the test environment; it compiles Stan even
when the resulting point is consumed by RK.

`component_prior_inputs.jl` checks component formula priors that read the
caller's parameters through inputs: population-effect locations and scales and
a component-local `|ID|` block's SD prior. It compares compiled Stan densities
and gradients with an independent density, checks each input's contribution
along its coordinate, and covers a nested call and a call whose input is a
number. The SD case is also checked on `RKBRMI`. It accepts testset substring
filters; run it as a standalone script in the test environment.

`component_plain_hsgp.jl` checks an `hsgp` term in the body of a plain component
against the same term in the model: its densities, its replay on new rows, and,
through `rk_logdensity_problem`, its density and gradient, also in a nested
component and with correlated levels. It accepts testset substring filters.

`component_reassigned_inputs.jl` checks components that assign to their own
argument (`v = log.(v)`) on both backends: each one against the same component
with a new name for the result, on the fit, on new data and, on `RKBRMI`, from a
saved fit. The arguments are data columns, numbers, model values and record
members. Start values are checked on both backends. It also checks that a fit of a column the component computes keeps its
training values on new data, and that a `constant(...)` refuses to read a name
the model assigned above. It accepts testset substring filters; run it as a
standalone script in the test environment. It compiles five Stan models.

`component_prior_scalar_fields.jl` checks component priors that compute an
argument or a bound from a scalar data input, such as
`LogNormal(log(entry.guess), 1)`, on `RKBRMI`: members of a record collection
with different values share one program, with densities and gradients compared
with an independent density. It also replays fitted states whose program holds
the number instead of the input. It accepts testset substring filters; run it as
a standalone script in the test environment.

`component_open_bounds.jl` checks `nothing` as an omitted bound inside a record
component: a weighted `double_interval_censored` delay, a censored and a
truncated response, each on `RKBRMI` (density and gradient) and in compiled Stan
against an independent density. It also checks a member's SD prior that the
parent samples and a model's group SD prior, where `nothing` must give the same
Stan program and RK density as `Inf`.
It accepts testset substring filters; run it as a standalone script in the test
environment.

`component_start_values.jl` checks native component-local starts, recursive
scalar prior medians, repeated and nested call paths, constrained values,
explicit precedence, numeric-base preservation and input immutability.
The default run only builds RK models. Add `--stan` for compiled Stan
readback and cross-backend physical-point parity.

`matrix_start_values.jl` checks top-level LKJ Cholesky starts at identity and
nonidentity factors, matrix shape and support, unchanged base values and input
immutability. It also combines top-level matrices with scalar/vector starts,
component-local factors and prior medians. Add `--stan` for independent
compiled-Stan readback and physical coordinate parity.

`component_formula_starts.jl` checks `component_inits` entries that name a
component call's own linear predictors and shared `|ID|` blocks: link-scale
coefficients, block scales, correlation, covariance and per-level effects in
repeated and nested calls over different levels, component-local coefficient
and scale prior medians, unchanged top-level values and refusals. The default
run only builds RK models; `--stan` adds compiled readback of each call's
predictor values and cross-backend physical-point parity.

`smc_tuning_lifecycle.jl` checks adaptive pilot interruption before any draw and
during a later grid pilot, nested Treebars progress, input ownership, endpoint
and configuration validation, and exact fresh-process replay from both a
serialized partial and the latest disk checkpoint. It covers initial,
cumulative-update, selective carried-window and prepared sparse-Laplace targets
using small synthetic models. Run `test/setup_env.jl` first for the pinned RKPPL recovery contract and
Treebars 0.1.7 (0.1.5 or later), then `julia --project=test test/smc_tuning_lifecycle.jl`.

`smc_worker_forwarding.jl` checks that BRM forwards ReactiveKernelsPPL 0.1.100's
worker controls on the same four targets: `grid_start=:independent` reaches every
`brm_smc_tune` route and gives the same schedule at one and several workers, and
`nthreads` on every `brm_smc_resume` route replaces a production checkpoint's
saved worker cap without changing the resumed cloud. Its assertions hold at any
thread count; run `julia -t 4 --project=test test/smc_worker_forwarding.jl` to
also exercise concurrent pilots and workers.

`smc_rescore.jl` checks explicit production-checkpoint rescoring for initial
fits, first and later cumulative updates, ordinary and compact carried windows,
and initial and updated Laplace problems. It perturbs saved endpoint scores by
one or two ulps, requires strict resume to refuse them, and checks that rescore
returns an unchanged-input copy whose continuation matches exact same-host
replay. It also checks tolerance forwarding, audit history and data/model guards.
Run `julia --project=test test/smc_rescore.jl` with RKPPL 0.1.156 or later.

`smc_generated_law_recovery.jl` stops an adaptive pilot of a small `gmrf(...)`
field model at initialization in one Julia process and resumes it in another,
through `smc_generated_law_process.jl`. The consumer reads the raw law before
building any model. It compares BRM’s program identity statements across
processes and requires exact window and schedule replay from a serialized
partial and from disk. The `setup_env.jl` pin also carries the selective-window
capture-footprint repair, covered by `smc_window_selective_api.jl`.

Run `julia --project=test test/fitted_constants.jl "a component"` to check
component constants on both backends. These tests cover arguments used only
inside `constant(...)`, name collisions with module globals, evaluation once
per call, and replay with changed data.

`scoped_components.jl` checks function-style BRM components with independent
local priors, explicit shared inputs, nested calls, vector results, and plate
cells. It compares normalized densities and native Reverse gradients with
independent references and compiled Stan, and checks source/documentation
inspection, constrained-value and coordinate round trips, row selection,
offsets, and frozen or refitted preprocessing. Native RKPPL documentation
retains component headers and local provenance at each nested call site.
Run it as a standalone script in the test environment; StanBlocks 0.2.25
preserves keyword labels when a component is called inside a plate, and
ReactiveKernelsPPL 0.1.93 retains authored documentation.

`component_settings.jl` and `component_collections.jl` cover declaration
guards, keyed replay, independent time grids and fitted smooths.
`component_collection_groups.jl` compares shared and local intercept
blocks with explicit models. `component_member_population.jl` addresses each
member's population coefficients by its key against the model that writes
each member out, and checks the coordinate transport of member coefficients,
including the scalar coefficient of an intercept-only member and a member
whose intercept sits beside its margin in the parent's block, addressed by
unconstrained and constrained names. `component_member_linked_parentblock.jl`
checks a member's linked predictor beside its parent-block margin
(`logit(share) ~ 1 + (1 | parentblock(:p) | g)`, also with a covariate, and
`log(rate) ~ 0 + (1 | parentblock(:p) | g)`) against the identity spelling of
the same member: compiled Stan and native RK densities and gradients, the
RK-Stan coordinate transport, and each member coefficient's address. It also
checks the link that `brm_ranef_sd_coordinates` and `brm_ranef_draws` report for
each member margin, against the member's value as the compiled model computes
it, and that unlinked members report `identity`.
`member_margin_sd_priors.jl` checks the SD priors a member states for its own
parent-block margin (`sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)`,
direct laws and known values) against the model that writes each member out:
compiled Stan and native RK densities and gradients, the SD and effect readers,
adaptive centering's derived scales, replay, and the refusals.
`component_collection_observations.jl` checks
Gaussian, Student-t and censored readings of a shared subject trajectory,
including readings indexed into each instrument's fitted curve.
`component_observe_removed.jl` checks that an `@observe` clause and its
`observe(collection, s, trajectory)` call are refused, each at its own line,
with the explicit spelling, and that this spelling, exactly as the refusal
shows it, fits the same model (native RK and compiled Stan against a
plain-Julia oracle, and each member's keyed locations). The fixtures that used
the clause check its explicit spelling, a trajectory argument and the member's
own subject plate, against the oracles the clause was checked against:
`component_collection_observations.jl`, `component_collection_groups.jl`,
`component_collection_named_returns.jl`, `component_length_scale_floor.jl`,
`component_member_ranef_observed.jl`, `rk_fitted_state_collections.jl` and
`rk_jax_member_inputs.jl`.
`component_member_readings.jl` checks the predictive draws and log densities of
members that observe their own record field, selected by member key: ragged
readings, subjects and members without readings, two declarations of one
collection, replays and a new population, against densities computed from each
member's fitted locations.
`component_record_observations.jl` checks members that observe their own field
with a statement of the component's body (`entry.y .~ Normal.(a, entry.s)`, and a
weighted, double interval-censored delay), without a declaration guard: native RK
densities and gradients against a plain-Julia oracle, the guarded spelling and
compiled Stan. It also checks which left-hand sides are still refused.
`component_missing_responses.jl` checks `mi(v) .~ Normal.(a, 1)` inside a
single call and `mi(entry.v)` inside guarded and unguarded record members.
Members have zero, one or two missing entries. The test checks the likelihood
separately, then compares RK log densities and reverse gradients with separate
model-scope declarations, compiled Stan and a sum of Normal log densities
over the observed entries. A separate read of the raw vector in the caller
still rejects missing data.
`component_length_scale_floor.jl` checks `length_scale_floor` in a record
member's own `length_scale(trend, hsgp(config.time))` prior, with and without
a declaration guard: each member against the same smooth fitted alone
(compiled Stan density and gradient, the floor read back with
`brm_length_scale_floor(...; submodel)`), native RK against compiled Stan, a
member beside a `parentblock` margin, and the name's refusals elsewhere.
`component_member_grouped_hsgp_scales.jl` checks a record member's grouped
`hsgp(record.x; by = record.g)` whose length scale and amplitude are the
member's own computed values: `exp(w)` with a fixed amplitude, both scales
inline, both through named locals that share the block's own local names, and
one operand read by both scales.
The members are ragged (three modes over three levels, four over two). Each
case compares the native RK density and reverse gradient with a plain-Julia
oracle at two points, each member's spectral scales and returned curve, the
packed order of the 9 + 8 weights (member, then mode, then level), and checks
that moving one member's scale coordinate leaves the other member unchanged.
`rk_centering_cells` couples all 17 weights in one chart cell; its log scales,
maps and density are compared with the same oracle, and moving one member's
length scale moves only that member's log scales.
It needs ReactiveKernelsPPL 0.1.420 or later, which resolves a nested
submodel's free names in the calls around it (RKPPL snag
`nested-submodel-405c01f0`).

`component_collection_named_returns.jl` checks record components whose named
return holds a per-member vector: a curve beside a fitted scale, and a margin
of the parent's correlated block beside two scalars. It prepares the native
program under `type_stability = :error` and compares densities and gradients
with a hand-written density, an explicit model without components and compiled
Stan. It needs StanBlocks 0.2.57 and MutatingFunctions 0.1.2. Two
testsets return a curve that is the record's own data: ragged across members,
beside a member whose curve is fitted (two plates), and with no guard. Their
members' plates index two returned vectors and their records name a field
`subject_rows`, which needs generated names that never end in `__` (checked
directly too). Replay on new curves binds them as a fresh build does. The RK
test with observations inside the member queries a data-only return and a
fitted sibling's return before and after replay.

`component_cell_returns.jl` checks returned plate collections through direct,
aliased and nested component calls. It
verifies row/channel selection, strict per-row dependency footprints, emitted
source replay, normalized densities and native gradients against compiled Stan.
Run it as a standalone script in the same test environment.

`component_cell_vectors.jl` checks components that declare vectors or matrices
and are called in a `@plate` cell: sizes from a literal, scalar data, a
`constant(...)` and an expression in the component, nested calls, named
returns and two calls in one cell. Each model's RK density and gradient equal
an independent density written with Distributions, and the compiled Stan
program's under `brm_coordinate_transport`. Its replay set checks frozen and
refit replays of the data the cell's component owns. The sets are independent
and take a filter each, so they can run in parallel processes.

`declared_length_refit.jl` checks that a refit replay on SBBRMI sizes a declared
vector or matrix by the new data, at model scope, in a component and in a nested
one, for plain, expression and column lengths. Each refit equals a build on the
new data, and RKBRMI has as many coordinates. A frozen replay, and a refit whose
data omit the field, keep the fitted length.

`component_argument_lengths.jl` checks a component call's argument written as an
expression over data (`z ~ effects(n_levels - 1)`) as the size of the
component's declarations, at model scope and in a `@plate` cell, against the
same kind of independent density and the compiled Stan program. A model value
stays refused as a length.

`rk_cell_response_lengths.jl` checks designs without a response for `@plate`
cells that read no other data column: replays, stored fits and prior draws on
fewer and more rows, against the same law outside the cell. A cell that reads
the response's values still refuses such a design.

`component_direct_rows.jl` checks direct downstream reads of component cells
with shared matrix inputs, including nested calls and a component result as
the plate's only extent. It compares physical values, normalized densities,
native Reverse gradients, compiled Stan and strict selected-row dependencies.

`readable_model_text.jl` checks what a reader sees of a printed model and its
description: record members under their keys, no source places, rounded
numbers, notation entries that say something and headings at the caller's
level. It also checks that a declaration keeps the text that a fitted state
exported by an earlier version stores.

`authored_documentation.jl`, `authored_documentation_binding.jl`,
`authored_documentation_printing.jl`, `authored_documentation_rk_source.jl`
and `authored_documentation_rkppl.jl` check ordinary Julia documentation through
binding, composition, readable source replay, scientific descriptions, artifact
metadata and native RKPPL lowering. They verify exact declaration scopes and
unchanged numerical results. Run each as a standalone script in the test
environment after `test/setup_env.jl`; native metadata requires RKPPL 0.1.93.

`adaptive_centering_bounds.jl` checks bounded random-effect scales against
BridgeStan's constrained values, correlated centered and noncentered maps,
their Jacobians, Enzyme gradients, centered replay, and stable log-scale tails.
Run it as a standalone script in the test environment.

`rk_interval_tails.jl` checks interval-censored Normal responses through
`RKBRMI`: pointwise and total log densities, native Enzyme Reverse location
and log-scale gradients, and input immutability. Synthetic intervals cover
both tails through 400 standard deviations and moderate controls at two
parameter points. Independent 256-bit MPFR masses, analytic derivatives and
central differences supply the references. Run `test/setup_env.jl` first to
select the RKPPL 0.1.60 / DistributionKernels 0.1.1 repair, then
`julia --startup-file=no --project=test test/rk_interval_tails.jl`.

`powerscale.jl` checks BRM's density assembly against the compiled Stan
target and its PowerScaling.jl adapter against the pre-extraction Gaussian
sensitivity table. Generic CJS, PSIS and sensitivity tests live in PowerScaling.
The bootstrap supplies its pinned 0.1.0 release on Julia 1.10 too.

`nlme_laplace_matrixfree_algebra.jl` checks the derivative of the fixed-probe
Lanczos determinant against independent two-dimensional identities, including
noncommuting curvature, mixed exact/operator components, ICAR soft constraints,
conditional draws and explicit solver failures. `nlme_laplace_matrixfree.jl`
checks nonlinear row/cell/sum gradients, evaluation-history and copy invariance,
plan/ladder policy retention and nonconcave mode searches.
`nlme_laplace_matrixfree_subset.jl` compares restricted row and nonlinear-sum
plans with fresh preparation, including gradients of newly sampled effects.
The synthetic drivers
in `research/matrixfree_conditional/` measure operator/exact algebra and a full
Poisson/ICAR target separately; neither represents a fitted consumer model.

`cdar_laplace_coordinates.jl` checks independent AR(1) state integration against
an exact Gaussian marginal and public innovation-coordinate densities. It covers
nonlinear exact/operator gradients, fixed and derived persistence, single-step
paths, sparse support growth, plan restriction, chain copies, and public latent
means and variances against a dense conditional oracle.

`runtime_constants.jl` checks strict RK inference of runtime `constant(...)`
expressions from `brm(source; mod)`, changed fit inputs, frozen inputs, and
printed-source round trips. It exercises constants feeding a parameter-dependent
helper, so they remain graph recipes rather than bind-time data.

`revise_ar1.jl` loads Revise before BRM, checks that all 16 AR(1) submodels
match their anonymous `@slic` definitions in the StanBlocks extension, and
rescans BRM and the extension twice. It then edits and restores a method
in a private copy of the extension file that registers the models. Each
rescan checks the edited method, the live method, and the identities of
both sets of models. Run it as a standalone process with
`julia --startup-file=no --project=test test/revise_ar1.jl`.

`nlme_laplace_values.jl` checks sparse integration of model-scope observations:
gathered predictors on distinct row axes against an exact Gaussian marginal,
and derived count likelihoods against equivalent plate cells and numerical
derivatives. Automatic plans retain these likelihoods and gate their latent
terms with the per-block importance diagnostic.
`ragged_factor_preparation.jl` checks that a wide predictor's mixed column
types prepare type-stable ragged factors whose values equal the full model's
pointwise densities.

`draw_trees.jl` fits a small hierarchical model with WarmupHMC, then checks
the optional TreeArrays draw APIs: descriptor labels under permuted names,
views and allocation size, unequal chain lengths, ragged random-effect blocks,
predictive and conditional outputs, RK values, and `nanquantile` through
`TreeTable` to AlgebraOfVega. `ranef_draws.jl` and `level_correlation.jl`
also check the labelled wrappers against their existing independent oracles.
Use `julia --project=test test/setup_env.jl` first; it pins the optional
plotting dependencies as well as the fitting stack.

`rk_draw_tree_matrices.jl` checks ordinary RK matrix readouts against explicit
array calculations, including singleton and non-square shapes, saved matrix views,
unequal synthetic draw batches, and existing scalar/vector/matrix plate cells.
It checks backing identity without fitting or compiling a Stan model.

`draw_tree_coordinates.jl` checks random-effect parameter trees for known scales,
correlated and centered effects, stratified blocks, Student-t mixing weights
and shared predictors. Distinct supplied values and shuffled constrained names
verify level/margin storage order. Unequal chains give the same R-hat and bulk
and tail effective sample sizes as direct column selection, without copying
draw storage. The fitted `draw_trees.jl` fixture also checks the standardized
tree against compiled Stan's scaled, correlated effects.
Pointwise model assignments and population contributions retain observation
coordinates; unrelated equal-length vectors cannot acquire them by shape.
Scalar model constants and scalar data inputs preserve those coordinates through
aliases and chained transforms. The fitted fixture checks their values against
compiled Stan and their pooled summaries against direct draw extraction.

`ragged_draw_trees.jl` checks ragged top-level and in-cell response axes,
group-aggregate likelihood widths, constrained-name permutations, shared
backing, quantiles over unequal chains, and changed-design replay with an
omitted response. It uses deterministic unconstrained points, not a fit.

The files in this directory are standalone scripts, not a `Pkg.test` suite.
`smc_window_identity.jl` checks carried-posterior identity across dictionary
rebuilding, array padding, shared values, copying and serialization, plus
window update/tuning, checkpoint replay and mutation rejection through the
public APIs. It also checks that a Laplace checkpoint's identity leaves out the
levels a random slope over a categorical column observed, which versions before
0.3.191 did not record. `smc_window.jl` additionally checks replay in a fresh process.
`plate_derived_inputs.jl` checks computed arrays read directly by plate cells:
transformed hierarchical predictors, chained assignments, gathers and
concatenations, including a derived array as the plate range. Independent
normalized densities and finite differences agree with native reverse and
compiled Stan; printed RK source and changed-data replay are checked too.
`rk_scalar_plate_locality.jl` checks collected scalar plate outputs through
broadcast observation locations: strict selected-cell queries, ordinary Enzyme
Reverse gradients, independent analytic values, and bounded allocations as
the number of observations grows. The test environment pins RK 0.1.51 /
RKPPL 0.1.53, including scalar-helper type inference and guarded captures.
`rk_field_offset.jl` checks coefficient-one offsets of declared scalar plate
outputs and explicitly gathered helper outputs. It covers both output orders,
reader-first composition, unequal axes, repeated and reordered reads, normalized
density, native reverse and Stan gradients, complete printed-source replay,
immutable inputs, and bounded selected-row allocations. Vector cells with an
accidentally matching flattened length must not establish a scalar row axis.
`laplace_plan_reuse.jl` counts actual row/cell derivative preparations and
compares retained plans with freshly prepared targets, including strict
subsets of row, plate and sum factors. It checks marginal values, gradients,
finite differences, independent workspaces and backend/AD changes.
`laplace_shared_prefix.jl` checks helpers shared by ordinary and sum factors:
exact mixed derivatives, strict local supports, retained subsets, independent
copies and matrix-free covariance contractions. Synthetic scaling fixtures
check that preparation retains only local supports and shared derivative
sweeps allocate approximately in proportion to the number of cells.
`laplace_cell_routes.jl` checks that both routes of a cell with no sums, compact
operators and the factor outer, give the same marginal value and gradient,
including a cell wider than the HVP batch, a retained plan and a copy. It forces
the factor route for one testset by overriding the locality report, and a helper
that hides its rows from both routes is refused by name. A stiff cell whose
population intercept is aliased with an integrated effect keeps the factor route's
gradient equal to the compact route's, whose Cholesky of h never sees the augmented
system (it read -50401 for -2.16 on the rotated form).
`plate_selected_outputs.jl` checks nested selection of shared vector outputs
across plates with different cell counts: data-only and parameter-dependent
outputs, fixed and varying widths, both output orders, reader-first composition,
and lexical binding preservation. Native reverse and compiled Stan match an
independent density and gradient.
`plate_capture_dependencies.jl` checks whole-value captures in composed plates:
late parameter dependencies, cell-local name collisions, scan-local names,
and compiled Stan/native density and gradient agreement with an independent oracle.
`plate_vector_capture.jl` checks that `v[i] + sum(v)` uses the full vector in
the sum. It compares RKBRMI and compiled Stan with a Julia density and analytic
gradient, then checks a cross-subject predictor read and nested lexical scopes,
and that a prior address such as `length_scale(field, gmrf(…, time[p]), time)`
leaves the slice `time[p]` its own name (snag `gmrf-cell-field-0112d4b3`).
`rk_multigroup_replay.jl` checks coordinate multigroup HSGPs across changing
windows, including data-free state serialization, shared weight identities,
new and returning labels, reordered levels, cached binder validation, frozen
prior preprocessing, and dense tensor-field values and native gradients.
`rk_resample_binder.jl` checks a draw of the fit on designs that resample
groupings through `rk_design_binder` (snag `rk-replay-with-r-bf059724`): fewer,
as many and more new levels than the fit, a correlated block shared by two
predictors, a multi-membership block and a data-free fit, against the fit's own
values and closed forms at a draw whose coordinates all differ, and the refusal
of a `gr(g, by = s)` design with other level counts. Run it with
`julia --project=test test/rk_resample_binder.jl`; it needs no Enzyme.
`rk_new_population.jl` compares RKPPL's generated Gaussian and Student-t
effects with explicit draws at known posterior positions, including the
largest UInt64 position, then supplies them to a batched reader. It checks
the Gaussian means, variances and correlation, weighted membership with missing labels,
grouped HSGP weights and hyperparameters, concurrent chunks and saved fits.
It compares live and reopened draws after renaming membership levels and
checks which blocks to redraw when a joint response shares the membership
columns with a response omitted at fit time or only at prediction time.
It also mutates a previous design's label buffers to check that a cached
query still draws the requested number of levels. Run it with
`julia --threads=2 --project=test test/rk_new_population.jl`.
`rk_joined_resample.jl` checks conditional Gaussian and Student-t moments,
both orders of retained effects, changing labels at the same row count,
shared R2D2M2 scales and independent draws for another grouping.
`rk_collection_resample.jl` checks record-field selectors, zero and sampled
effects for parent and member groups, grouped HSGPs, fitted coordinate
metadata and public named returns. Each Student-t member keeps its fitted
degrees of freedom and its own random streams when a sibling becomes empty.
For members with R2D2 budgets, doubling one record's reference scale at a
fixed draw position doubles only that record's new effects.
A cached draw stays paired when the caller edits an earlier categorical
label. A saved fit opened on a different number of curves still accepts
the original posterior draws. The tests also check printed-source replay
and a fitted-state fixture exported by BRM 0.2.486. Run each file with
`julia --project=test test/run.jl rk_joined_resample` or
`julia --project=test test/run.jl rk_collection_resample`.
`rk_grouped_anisotropic_hsgp.jl` checks per-axis length scales of grouped
HSGPs: independent, sampled, known and multigroup correlations, default and
explicit floor bounds, fixed scales, term starts, shared readers and frozen
replay. Compiled Stan densities and gradients agree with native Enzyme and
coordinate-wise finite differences.
`plate_vector_parameters.jl` checks declared vector priors read by plate cells:
literal and data-dependent extents, joint-normal and simplex axes, scalar
hyperparameters, standalone parameter axes, replay, and extent validation.
Downstream plates read complete vectors from earlier cells, including outputs
followed by another assignment in their cell.
Compiled Stan and native reverse gradients are compared with independent densities.
`matrix_parameters.jl` checks declared matrices, `W[1:m, 1:n] .~ Family.(...)`
and `eachrow`/`eachcol(G[1:m, 1:n]) .~ Dirichlet(...)`: printing, equal
compiled-Stan and native densities and gradients for an elementwise matrix,
simplex slices against their Dirichlet densities on both backends, data
extents, a data-sized `Dirichlet(K, a)`, refusals, and plan roles.
Slices with a sampled concentration, like `hierarchical_simplex.jl`'s simplex,
are sampled in StanBlocks' stick frame, whose `jacobian = false` density keeps
the frame's Jacobian: both files check Stan's density against the law pushed
through Stan's own map (`stan_pushforward.jl`).
`hypot.jl` checks stable elementwise formula norms on RK and Stan: scalar and
vector operands, full densities and native gradients, replay, predictor terms,
offsets, and overflow/underflow controls. It uses the StanBlocks 0.2.12 pin
from `setup_env.jl`.

`nlme_laplace_sums.jl` checks sparse sum-cell integration against exact
Gaussian marginals, conditional covariance and full-model derivatives, plus
automatic selection, marginal optimization, independent copies and scalar
curvature sign changes. Indexed direct predictor reads beside sums retain
four outer coordinates at 16, 64 and 4,096 effects (RK 0.1.39 / RKPPL 0.1.33).
`laplace_factors.jl` checks the compact factor chain
rule and bounded covariance square-root action, and that outer curvature up to
1e10 costs the augmented solve neither its residual nor the selected covariance
blocks. The end-to-end scaling
driver is `research/sparse_laplace_factors/fitting_scaling.jl`.

Sum-cell tests require the public SelectedInversion revision recorded in
`setup_env.jl`; registered 0.2.2 does not include its KLU API. The paired KLU
0.6.2 fork retains the current solver and locking while supporting Julia 1.10's
eager SuiteSparse initialization. The bootstrap selects both exact revisions
from host mirrors, falling back to their public origins when needed.

Run any one of them with:

```sh
julia --project=test test/adaptive_centering_bridgestan.jl
```

`bounded_lognormal_moments.jl` checks ordinary `mean`/`var` expressions over
a lower-truncated LogNormal and its separate support log probability in scalar
and plate models. It compares compiled Stan and native Enzyme gradients with
high-precision moment references and independent finite differences, including
deep tails, nearly certain survival, and a parameter-dependent bound. A grouped
model checks NLME unit attribution and unit/full-model density and gradient
agreement. The survival
event is an explicit likelihood factor; normalized moments alone do not add it.
The exact Distributions fork and StanBlocks revisions are pinned in
`Project.toml`; the bootstrap can materialize review
candidates from the fleet mirrors before their publication.

`smc_laplace_matrixfree.jl` checks fixed-target checkpoint replay, owned
operator buffers, rejection of changed numerical policy or retained probe and
reference values, conditional completion and cumulative-data reference reuse.

`smc_laplace.jl` checks outer SMC over all RK-backed embedded-Laplace
implementations against exact Gaussian marginals and completed joint moments,
with scalar quadrature for the generic/structured model's sampled scale,
independent pilots/workspaces, frozen cumulative updates, identity refusals,
non-Gaussian completion, zero integration, interruption, weighted ladder
resampling and fresh-process checkpoint replay. It uses the RKPPL 0.1.57
prepared-target adapter and Enzyme's concurrent-GC repair. Pass testset title
substrings to run a focused subset; run with two Julia threads for the
serial/threaded comparison.

`smc.jl` checks RK-only batch and cumulative-data SMC against analytic
Gaussian posteriors and evidence, deterministic continuation and checkpoint
replay, unchanged caller RNG, frozen training preprocessing, incompatible
groups and mutated-data refusals, and a synthetic deterministic recurrence.
It uses the optional SequentialMonteCarlo and WarmupHMC extensions.

`smc_nonfinite.jl` checks that batch fits and cumulative updates expose RKPPL's
`SMCNonfiniteError` directly, including with Treebars progress, with the exact
failing unconstrained point, compact rendering and serializable diagnostics.
Failed updates preserve the input fit's complete checkpoint, including its RNG.

`smc_tuning.jl` checks `brm_smc_tune` on the RK backend against the authored
correlated Gaussian oracle in `smc_tuning_fixture.jl` (a narrow sum direction
beside a wider difference direction, never supplied as a dense metric):
independent continuous pilots, bridge identities of initial and
cumulative-data schedules, exact continuation, and checkpoint replay across
Julia processes through `smc_tuning_checkpoint_process.jl`. `smc_adaptive.jl`
checks adaptive pilots with portable structured scales and an independently
learned, frozen normalized reference, replayed in fresh processes through
`smc_adaptive_checkpoint_process.jl`. `smc_correlated.jl` checks an explicit
correlated `SMCReference` and mutation `metric` built with
`WarmupHMC.scale_data`. `smc_tuning_frozen.jl` checks that update tuning
reprocesses cumulative data with frozen training preprocessing. They use the
RKPPL 0.1.55 and WarmupHMC 0.2.10 pins from `setup_env.jl`.

`smc_hierarchy_spread.jl` checks tuned SMC on a two-group hierarchy
`mu ~ 1 + (1 | g)` against an exact grid oracle of the population intercept
and log scale, with the group effects mixed analytically: the continuous pilot
and the adaptive pilot with the standard-normal reference reproduce the
oracle's spread. With RKPPL 0.1.47, the learned-reference regression checks
the retained-moment repair for ReactiveKernels snag `learned-smc-refe-cc5677a1`,
the forwarded `reference_inflation` control and reference/cloud spread diagnostics.
It retains the known population-intercept under-dispersion assertion: the
repaired-reference seed-101 run has SD 0.786 of the oracle, below the controls'
unchanged 0.8 lower bound. The reference repair is not an accuracy acceptance.

`smc_compare.jl` checks `brm_smc_runs` and `brm_smc_compare`: independent
bridges on an analytic Normal posterior and on the tuned correlated Gaussian
oracle agree with the exact means, SDs and evidence; the comparison is
deterministic for fixed seeds; fits of different data, of a different
previous posterior, or incomplete fits are refused by name.

`rk_captured_source.jl` checks that `rkppl_model(rk)` preserves submodel and
callable-provider densities, shares captured source across compatible replays,
and keeps frozen preprocessing in the binding, including training-free replay.

`filter.jl` checks the RK filtering adapter against deterministic recurrence
scores and a Kalman recursion, calibrated ensemble warm-up, independent group
updates, cooperative stream consumption, checkpoint recovery and bounded
retention. `filter_models.jl` contains the shared public synthetic models.
`filter_checkpoint_process.jl` is invoked in separate processes by that suite.
`filter_calibration.jl` additionally checks an explicitly drifting parameter
against analytic filtering, narrow-ensemble predictive calibration and the
completed-SMC-to-filter interface.
Its testsets accept the usual substring filters as trailing arguments.

`streaming_oracles_check.jl` validates the independent Gaussian and Kalman
references in `streaming_oracles.jl`. Sequential Gaussian windows must equal
the batch posterior and evidence, counting the prior once. The joint static
parameter/AR(1) oracle is checked against numerical integration of a separate
conditional scalar filter, including missing observations. These checks need
only Julia's standard libraries; they do not exercise the SMC/filter adapters.

`streaming_preprocessing.jl` checks a serialized fitted-state replay after
poisoning the training arrays, comparing its window likelihood with the
analytic density under the original scaling anchors. It also checks that the
serialized preprocessing size stays bounded as the training rows grow.

`filter_smc.jl` checks selected-static calibration from a latent-history fit,
owned RNGs and inputs, named identity refusals, warm state-only boundary
transfer and exact continuation of parameter learning. `filter_smc_process.jl`
runs as `write <path>` then `read <path>` in separate Julia processes; its
reader constructs only a one-slice model, never the old fit or training data.
`filter_smc_scaling.jl` measures fixed-work allocation and checkpoint retention
at 12 and 120 elapsed steps. These use `filter_smc_fixture.jl`.
`filter_smc_oracle.jl` compares the learned static parameter and predictive
normalizer with an independent joint Kalman recursion, using three seeds,
missing observations, an independent frozen pilot and forced replenishment.
It stays within a single window to separate particle accuracy from the
documented Gaussian/state-independence approximation at boundaries.

`smc_window_pilot.jl` tests correlated sequential windows against both their
actual carried Gaussian oracle and the full batch posterior. Independent
pilots tune kernels; completed clouds supply the next reference via `basis=:fit`.
Ownership, schedule identity, `reference_inflation` forwarding and exact
checkpoint continuation are also checked.

`smc_window_scaling.jl` checks bounded carry/checkpoint storage over 128 windows
and reports warmed initialization time at fixed particle/window dimensions.
Shared-host wall times are reported, not asserted.

`smc_window.jl` checks carried posterior summaries on new, nonoverlapping
windows: sequential Gaussian posteriors against a batch fit, unchanged caller
RNG and carried inputs, named source/data/preprocessing refusals, and bounded
summary size. `smc_window_process.jl` checks exact checkpoint continuation in
a fresh process that never constructs the training arrays.

`smc_window_selective.jl` exercises opt-in `coordinates=:auto` windows: old
priors are excluded, fresh priors include their old parents and transform
Jacobians, and omitted coordinates retain their carried conditional law.
Independent Gaussian and truncated-Normal references check posterior moments
and predictive normalizers. Storage checks compare 32 and 256 particles in a
10,002-coordinate growing frame, and lazy recovery checks a correlated omitted
coordinate without adding full-width particles. Its testsets accept substring
filters as trailing arguments. Repeated carries check that summaries stay
bounded after growth. `smc_window_selective_api.jl` checks owned coordinate maps,
compact pilot tuning, schedule identity and exact tuned continuation.
`smc_window_selective_process.jl` checks fresh-process checkpoint continuation,
coordinate maps, conditional recovery and the next carry while
preserving fitted standardization without the original training rows.

`rk_vector_extent.jl` checks data-driven declared-vector extents through emitted
RK source, fitted replay and design binding. It covers integral expressions,
growing versus fixed replay, shrinking refusal and an unrelated scalar input
whose value happens to equal the extent.

`test/Project.toml` is a superset of the root project: it carries every package
that any `test/*.jl` loads, so no test file fails at its own `using` line the way
three of them do under `--project=.` (see below).

One deliberate absence, and it is a standing rule rather than a gap:
**`ForwardDiff` is not in this environment and is not coming back.** BRM
differentiates with Enzyme only — every gradient in this suite goes through
`AutoEnzyme()` via `DifferentiationInterface`. No test file loads ForwardDiff,
so there is nothing here to work around; do not add it back to make a new
gradient site easier.

`plate_completed_values.jl` checks direct and gathered plate reads of
ordinary and total-constrained completions, including transformed gathers
and forward assignment dependencies. Compiled Stan densities agree with an
independent full-density calculation; RK values and reverse gradients agree
with Stan under centered and noncentered completion coordinates. The script
also checks replay, printed RK source, predictor gathers, row-axis validation
and preservation of in-cell response coverage errors. Run it with the test
environment above; its `@stestset` blocks accept substring filters.

`infinite_censoring_bounds.jl` checks exact `-Inf` and `Inf` response bounds
through SBBRMI and BridgeStan: lower, upper and two-sided Normal and Student-t
censoring, alongside interval-censored LogNormal evidence. Finite and infinite
bound scenarios compare normalized densities and gradients against independent
CDF, CCDF and density calculations. Run it with
`julia --project=. test/infinite_censoring_bounds.jl` or the test environment.

`rk_infinite_censoring_bounds.jl` is its RKBRMI counterpart on the formula
(structural) route: per-row `-Inf` lower and `Inf` upper bound entries on
censored, two-sided, truncated, interval-censored and Student-t (sampled scale
and degrees of freedom) responses. Each case checks the value against an
independent Distributions.jl oracle, the native Enzyme Reverse gradient against
its central differences, the same model with ±1e300 stand-ins for every
infinity, and SBBRMI's compiled Stan density and gradient. It also checks that
NaN, the opposite side's infinity, a bound column also read as a covariate and
a column read as both a lower and an upper bound stay refused. Run it with the
test environment; its `@stestset` blocks accept substring filters.

`rk_interval_open_below.jl` checks interval-censored responses whose lower end
is `-Inf` (rows open below) through `RKBRMI`, mixed in one response with closed
intervals and rows open above: Normal, frequency-weighted, Student-t,
intercept-only, Normal-mixture and scalar-location models. Each compares the
value and pointwise rows with an independent Distributions.jl oracle, the
native Enzyme Reverse gradient with its central differences, and the
single-family formula models with SBBRMI's compiled Stan density and gradient.
A model fitted on closed rows also replays onto rows open below. `Inf` and
`NaN` responses, and `-Inf` without interval evidence, stay refused. Run it with
the test environment; its `@stestset` blocks accept substring filters.

`kernel_closure_dots.jl` checks that a deprecated `kernel(...) do` cell takes
the dotted laws of an `@plate for` cell. Each dotted cell must give the undotted
cell's Stan program and its RKBRMI coordinates, log density and gradient: one
law per entry, a Stan family token, two responses, a bound per entry, cell
draws and `@scan` statements. It also checks that the cell prints as written,
replays from that text and from a fitted state, and refuses a dotted statement
that is no law per entry. Run it with the test environment.

`kernel_ragged_broadcast.jl` checks Stan source emission and stanc acceptance
for modeled secondary-axis arguments in plain and nested dotted calls. It
covers interleaved rows, shared random effects, empty groups, raw-data controls
and preservation of field and keyword names. Run it with
`julia --project=. test/kernel_ragged_broadcast.jl` or the test environment above.

`plate_output_reads.jl` checks that a model can read each indexed output of
an `@plate for` cell by name. It covers observations written above and below
the cell, a model reading both outputs, one cell reading another's output,
and per-cell reads (`sum(tot)`, `tot[2]`) of scalar and vector cells.
The tests compare log densities and gradients as the output order changes.
For vector cells, they also compare RK's Enzyme gradient with BridgeStan
at three shared points for each output order (todo `1svm4l1`). Other cases
cover an omitted response, `reprocess`, and rejection of a name written by
two cells. Snag `model-scope-read-3649ae8a`.

`plate_output_helpers.jl` checks model-scope whole-value helpers receiving
matrix, vector and higher-dimensional plate cells. Independent normalized
density and finite-difference gradient oracles cover positional and keyword
arguments, likelihood arguments, non-last outputs, reader-first order,
data-only cells, replay with empty cells and changed row counts, and ordinary
Reverse AD. For a flat response, `reduce(vcat, out)` concatenates the entries
of vector cells. The tests compare RK and compiled Stan values and gradients
with an empty cell and reject a single broadcast over whole vectors even when
cell and observation counts agree. They also check printed-source replay and
`addprop` on the concatenated locations, assigned or in the law, with a shared
or per-row additive scale. Run with
`julia --project=test test/plate_output_helpers.jl`; testset substring filters
are supported.

`plate_grouped_outputs.jl` checks grouped reads of both outputs from another
plate through `rows = groups(group => labels)` and `value[rows[k]]`.
Compiled Stan and native RK densities and gradients match an independent
oracle, including interleaved rows, an empty group, either output order, a
reader written before its producer, and replay onto changed groups and row
counts. Its testsets accept substring filters.

`walk_forecast.jl` checks forecasts of the walk terms `rw(time)` and
`cdar(step; by=g, cor=C)`: a replay whose rows reach past the fitted grid keeps
the fit's unconstrained coordinates and draws the appended steps' innovations
in generated quantities, so each level continues from its fitted state (the
exact recurrence per draw, `N(0, I)` innovations, the one-step covariance
`sigma^2 (1 - rho^2) C`), also through `resample_groups`; a step inside the
fitted grid is refused, and `freeze_constants=false` samples every step. Set
`BRM_WALK_FORECAST_RUNTIME=0` to skip the compiled-model sets. Snag
`per-group-statio-059ae6f6`. It also checks `resample_groups` naming a `cdar`
term's `by` column: the levels the replay rows name, unseen ones included, are
redrawn in generated quantities (the exact recurrence per draw, `N(0, I)`
innovations, the stationary marginal SD), given the fitted levels the rows do
not name for a correlated `C` (the conditional factors and the first state's
conditional mean and SD); the fit's coordinates stay, `C` over the union of
levels is read from the replay data and checked against the fit, and it
composes with a resampled random effect. Snag `cdar-replay-new-57df8982`.

`column_type_size.jl` checks that a column's type does not spell its
expression tree: a 60-deep chain of model-scope assignments gives `ExprColumn`
/ `NamedColumn` types as small as a 3-deep one, and building, planning and
emitting it compiles no signature holding a column or prepared-expression type
longer than 4 KB. Types that spelled the tree made a 479-statement model's
build and RK planning compile for about ten minutes. Snag
`rkbrmi-start-up-8ed0a306`.

`shared_declarations.jl` checks that a model's cost grows with its statements,
not with the paths through them. Each chain has 20 or 40 statements, and each
statement reads the one before it twice. Binding, replay, `deepcopy`, both
backends' planning, the model view and the descriptor enter each definition
once, for data, model values, forward reads, matrix products, `@plate` outputs,
constants, covariates, offsets and `mi()` completions. The passes that rebuild
a model keep its definitions shared. Binding took 9.6 s at 20 such statements
before and doubled with each one. `RKBRMI` itself is not timed:
ReactiveKernelsPPL's lowering still writes each read out. Snag
`builder-exponent-53370bcf`.

`changelog.jl` checks that `CHANGELOG.md`'s newest heading is the
`Project.toml` version (`dev` §7.5).

`mi_group_totals.jl` checks `mi(x)::shares(total, rows)`, a completion whose
missing entries have known group sums: the plan's residuals and its refusals;
SBBRMI's density against an independent oracle (LogNormal, Gamma, the rows in
place, a completion nothing reads); RKBRMI against SBBRMI through the coordinate
transport, value and Enzyme gradient (the Gamma gradient is `@test_broken` on
registered Enzyme, repaired on Enzyme dogfood from `4c73c40`, Enzyme snag
`rkbrmi-gradient-519ec090`); frozen replay; the descriptor, the
description, `brm_start`; and refusals of real-valued laws.
Snag `mi-completion-wi-54222432`. It also checks
`RKBRMI(brmi; completions = :noncentered)` on such a completion: the same
coordinates and density as the centred lowering, its group terms in
`:pointwise`, SBBRMI agreement through the transport (LogNormal, an unread
completion, Gamma's value), and a Gamma law's free entries through their
support transform and density remainder (value, gradient and transport against
Stan). Snags `nlme-view-shares-f1cfaa71`, `brm-nlme-loglike-7c4b209b`.

`mi_lower_totals.jl` checks lower support declared by `truncated` or
`restricted` on shared completions, ordinary imputation and cell shares.
It compares the full Stan density, RK native Enzyme gradients and coordinate
transport with independent LogNormal/Normal density and Jacobian oracles;
covers scalar, row and live bounds, free rows, singleton boundaries, complete
groups, invalid budgets, source/frozen replay, output descriptors and starts.
The emitted group map is also checked for linear coordinate reads, allocation
and layout storage as group size doubles. Cell checks include Exponential
laws whose vector of lower bounds supplies their dimension.
Free-row checks require strict cell locality and compare native gradients with
analytic scores for default Exponential, scaled Exponential and Normal laws.
Run it directly in the test environment. `nlme_lower_shares.jl` runs in the
NLMEEstimation scratch environment below and checks bounded groups' fixed
unit variance, lockstep/unit densities and gradients, `check_protocol` and
per-cell coordinate locality. The RK 0.1.38 / RKPPL 0.1.32 test pin preserves
grouped-design shape facts (`group-plate-desi-9ffa5d79`) and binds data-computed
entry axes and tuple-geometry metadata before shape inference
(`prepare-a-strict-13a9e1b8`, `prepare-one-resp-b1f58f91`). Enzyme dogfood
`0e251cfb` with its declared libEnzyme `782c9d95` repairs the native HVP
(`custom-geometry-8640cc9d`). Both locality and `check_protocol` remain required
acceptance in the full consumer fixture. Snag `atlas-shifted-co-e72a3041`.

`rk_mi_bound_types.jl` checks that RKBRMI binds every `mi()` column as
concretely typed values (`<x>_raw`) and a `Vector{Bool}` presence mask
(`<x>_present`), never as a column of `Missing` unions: for a completed
covariate, an unread one, an `mi(y)` response, a completion with group totals
and a complete column, on the fit, on frozen `reprocess` replays and through
`rk_design_binder`, with the values equal to the data at the observed rows and
the mask equal to the data's presence. Snag `mi-raw-columns-r-2b85d8f9`.

`noncentered_completion_transport.jl` checks `brm_coordinate_transport` on
completions `RKBRMI(brmi; completions = :noncentered)` samples as standardized
draws: RK's `<column>.z_mis` against SBBRMI's centred `<column>_y_mis` through
`s = location + scale * z`, with the law's location and scale at the point.
Both point maps, the log density with the log-Jacobian `sum(log, scale)`, the
native Enzyme gradient against the Stan gradient pulled back through the
location and scale, and the physical check, for a law of data columns, a law
of parameters, a LogNormal law (Stan's entries are the logs) and a law reading
another completion. Snag `coordinate-trans-23993804`; the free entries of
`mi(x)::shares(total, rows)` are covered in `mi_group_totals.jl`, and NLME
unit draws reaching Stan in `nlme_joint_start.jl`.

`backend_agreement.jl` checks `brm_backend_agreement` on two compiled models, one
with a centered block on Stan and one with a standardized completion on RK. Both
agree as built. Wrappers around RK's problem then make each check of the report
fail: another log density or gradient, a point where one backend alone is
finite or raises, no comparable point, and an answer that changes after a far
point. It also moves matrices of draws both ways and compares them with the
moved columns.

`nlme_shares_units.jl` (test environment) reads such a completion with region
units: the centred reading refused, the non-centered grouped coordinates as
unit draws of the region owning each group (free entries beside them), the
group terms attributed to it, a group spanning two regions refused, lockstep
and unit-problem densities against the full RK density, and per-unit Laplace
and SVI. Its panel lives in `nlme_shares_fixture.jl`.
`nlme_shares_units_fit.jl` runs NLMEEstimation on that panel: the grouped
coordinates' family in `NLMEEstimation.fixed_omega`, `check_protocol` (with
the η Hessian blocks) and a short SAEM fit. Run it in the NLMEEstimation
scratch environment described below. Snag `nlme-view-shares-f1cfaa71`.

`nlme_completion_laws.jl` (test environment) checks `mi(...)` completions
whose law reads the units' draws on the NLME paths: `brm_nlme_view` refuses
their centred reading by name; the fits' `@brm` entry
(`BRM._brm_nlme_lowered`) non-centers exactly those completions, any
continuous univariate law (an interval Beta law here) keeping the centred
coordinates and density; one-unit and lockstep values, gradients and η Hessian
blocks agree with each other and with central differences, on the reported
panel (a region with no observed entry) among others; a completion whose law
reads no unit's draws stays centred and is accepted; and a regression-plan
`mi(y)` response lowers the same under every spelling. Snag
`brm-nlme-loglike-7c4b209b`.

`nlme_completion_axes.jl` checks gathered completion ownership on a shorter
response and on a reordered response with the same length as the subject
column, and ordinary completions with repeated rows on a longer response.
Shares, free entries, observed entries and downstream responses follow the
gathered subjects; groups spanning subjects are refused. A table with as many rows
as there are observations keeps its own rows, and a covariate with one row per unit
stays the unit's, though both are read through an index. So does a column whose law
has unit draws, such as an HSGP or `cdar` walk by group. Lower-bounded free entries
are unit draws with their exact density remainder. Lockstep and unit
densities and native gradients are compared with the full RK model.
Run it in the test environment. `mi_lower_totals.jl` also covers the bounded
coordinate transport, density, gradients, replay and per-row locality.
`nlme_completion_axes_fit.jl` uses the same panel in the NLMEEstimation
scratch environment below: both completion families stay fixed at unit
variance through `check_protocol` (including native Hessians) and a short
SAEM fit.

`nlme_offaxis_observations.jl` (test environment) checks `brm_nlme_model`'s
attribution of observations on rows other than the subject column's, on a
regional panel with a fragment of its own (`nlme_offaxis_fixture.jl`): its
published counts read through an index (`exp(log_f[f_obs])`), its suppressed
counts' residuals as a plate over its own groups, and a count that reads no
random effect. Each density's measured region is checked against the region
of its rows in the data, and the per-region likelihoods against the
pointwise densities summed by those regions; lockstep, per-subject cells and
unit problems against the full RK density; a residual whose rows lie in two
regions is refused, naming them; and per-unit Laplace and SVI run.
`nlme_offaxis_observations_fit.jl` runs `check_protocol` and a short SAEM fit
on that panel in the NLMEEstimation scratch environment described below.
Snag `nlme-model-obser-dd665aca`.

`plate_subset_response_sums.jl` checks a response on some of a predictor's
rows, the others observed only through group sums (suppressed cells of a count
table): SBBRMI against an independent density for Poisson and NB2 cells, a
frozen replay, and RKBRMI against SBBRMI. Snag `mi-completion-wi-54222432`.

`forward_reads.jl` checks that a statement may read a name declared below it:
a formula term computed from a parameter (with an `effect(...)` prior on its
coefficient), from an `mi()` completion or from data alone, a grouping, a chain
of assignments and the completed `mi()` column itself, each with the
declaration moved below its readers, give the same Stan program and the same
RK density and gradient as in source order; `merge` composes fragments that
read each other in either order, builders and built `BRMI`s alike; and a
fragment that only reads a data column no longer replaces another fragment's
likelihood of it. Snag `formula-covariat-5673c470`.

`rk_observed_response_terms.jl` checks formula terms computed from a response
the model observes (`raw .~ LogNormal.(0, 1)` beside `mu ~ 1 + standardize(raw)`):
RKBRMI against a hand-written density and Stan, with the law above and below the
formula; a bare integer response as a factor in either order; transforms,
interactions, gathers, offsets, factors, groups, an HSGP and
a component's argument against the same model over a copy of the column; merged
fragments; and frozen, restored and refitted anchors. Snag
`bind-standardize-f5277b98`.

`repeated_names.jl` checks that a name has one declaration: two statements of a
block, of `merge`d builders or of a component's body that declare one name are
refused when the block is parsed, with both statements and their lines, for
every pair of assignments, `~` statements, `@plate` outputs, `@scan` arrays and
groupings. Observing a value computed from data (`ly = log.(yp)`, then
`ly .~ …`) stays one declaration: a column, a number, a literal and a value
computed from another response give the coordinates, RK density and Stan model
of the same value given as data. One computed from parameters is refused when
the model is built. Snag `repeated-name-in-2755931b`.

`rk_inline_response_location.jl` checks a response whose location is computed
inline from model values (`y ~ NegativeBinomial2(exp(dev) * (…), phi)`) against
the same location assigned first: SBBRMI gives both spellings one density, and
RKBRMI agrees with SBBRMI (value and Enzyme gradient) on the assigned spelling
and, for a Normal location and scale and a Bernoulli probability, on the inline
one. The inline Poisson and NegativeBinomial2 cases are `@test_broken` until
the test environment's ReactiveKernels pin carries an RKPPL that lowers an
inline count rate (ReactiveKernelsPPL 0.1.2, RK main `f9a5c9c41`, ReactiveKernels
snag `rkppl-logistic-a-b6e04821`). Snag `rkbrmi-on-a-resp-017c6f44`.

`plate_gathered_predictor.jl` checks a predictor on its own rows that reads
another part's values through model-scope gathers (`c2 = c[pos2]` of an `mi()`
completion, `z2 = z[pos2]` where `z` reads part-1 data columns), read by a
`@plate` over a grouping of those rows: the gather is sized by its index, both
backends equal the twin with the part-1 columns gathered by hand (RK centered
and non-centered completions), RK equals Stan, and a part-1 column read directly
is still refused. Snag `rk-backend-predi-9a0c2121`.

`shared_latent_fields.jl` checks per-group HSGP fields shared across predictors
of different families (a linear model of coregionalisation): a field with no
likelihood of its own, gathered onto each predictor's rows and read there as a
term whose coefficient is the loading. Both backends give one density (one
field; two fields with lower-triangular, positive-diagonal loadings beside a
correlated random-intercept block), and RKBRMI's equals the loadings written
as model-scope arithmetic. Adaptive centring keeps the data columns' projection
beside a model-valued column (the field, or a covariate computed from a
parameter) in the native rows of both backends and in `rk_centering_cells`, and
keeps the unbounded coefficients beside a bounded loading; chart locations equal
the native rows. A whole-predictor R2D2 budget over the field divides by its
variance per draw (an override keeps the loading out), and a tuple `by=` is
refused with its reason. Snag `latent-gp-shared-fd07b491`.

`plate_grouping.jl` checks model-scope `rows = groups(group => labels)`
bindings that `@plate for` cells read as `x[rows[i]]`: `groups` itself,
identical Stan source, descriptor outputs and RK log density to the legacy
`kernel(ragged(x, group, labels), …) do` spelling, the omitted-response path,
the boundary refusals (including the retired `ragged(...)` statement and
in-cell read), and a per-subject linear predictor without a random effect read
as `x[i]` (BridgeStan and RK density parity with the old one-element ragged
gather).

`plate_grouped_response.jl` checks a flat response observed in the cell through
a binding, `y[obs[i]] ~ …`: density and gradient equal to the response grouped
by hand, bounds read through the binding (censored, scalar, truncated),
invalid vectors, the refusal of the retired formula-level `ragged(y, group) ~ …`,
and replay/resample regathering a grouped response and its bound.

`dirichlet_multinomial.jl` checks joint count vectors in plate cells:
shared concentration, ragged category vectors, model-derived probabilities,
normalized densities, Enzyme gradients, complete printed-source replay,
one pointwise contribution per vector, and NLME subject likelihoods,
gradients and Hessians. A multivariate Normal case checks the common whole-event path.
The support checks require `-Inf` for mismatched totals, negative counts and
noninteger counts, both pointwise and in the model density, without changing
caller data. The test bootstrap explicitly selects the public Distributions
fix `83cec5e3a8a35167d54f19da9dc5afb54f59273e`; the registered 0.25.132
release lacks that check, and an RKPPL version floor does not select the fix.
SBBRMI uses StanBlocks 0.2.8's native family. Compiled BridgeStan checks
compare normalized densities, gradients and pointwise units against RK;
ragged predictive vectors must contain nonnegative integer counts summing
to each declared total.

`plate_matrix_data.jl` checks per-cell matrices in a `@plate for` cell:
- per-cell matrix data, a pre-grouped `Vector{Matrix}` read as `X[i]`: RKBRMI
  and SBBRMI (BridgeStan) density and gradient against an independent oracle
  and each other, the descriptor's single required `X` input, and the
  flattened `reshape(Xf[i], n[i], k)` twin equal to it on both backends;
- a per-cell matrix bound to a local (a covariance whose size follows its
  cell): SBBRMI density and gradient equal to the inline spelling and an
  oracle, and the local addressed by `brm_output(d, :ccov)` with the right
  segments, with and without an empty cell.

Both need StanBlocks `c9504e99` or later (snags `ragged-matrix-da-163255e9`
and `binding-a-per-ce-e16efa8d`).

`plate_level_axis_keywords.jl` checks a predictor read through a `@plate`
grouping whose term keeps data off its rows: the levels' coordinates in
`cor = multigroup((x, y))`, a known `cor = C` on `hsgp`, on `gr` and on
`cdar`, and `car(area; edges = (from, to))`. Each plate model's RKBRMI and
SBBRMI (BridgeStan) density and gradient equal its plate-free twin's (the
`cdar` cases on SBBRMI only, since RKBRMI does not lower `cdar` yet; there
RKBRMI is only checked to pass the row check), `cdar` summed per step through a
`groups(t => steps)` binding equals the same `C` given by `constant(...)`, the term as a
predictor of its own beside a random-effect predictor equals the term inside
that predictor (on SBBRMI with `total_groups=()`, since under
`total_groups=:auto` only the first keeps an exact-total block; that program
is checked to evaluate), an RK
replay keeps the density, and a covariate with one value per level is still
refused as a row column (snags `rkbrmi-on-a-mode-0bd31c04`,
`cdar-cor-matrix-c8278be6`). Set
`BRM_PLATE_LEVEL_AXIS_RUNTIME=0` to skip the compiled-model sets.

`plate_mvnormal_observation.jl` checks a cell observing its slice jointly,
`y[rows[i]] ~ MvNormal(location, covariance)`, with the covariance computed in
the cell. The model is an aggregate benchmark: unit-level means and variances
summed to district totals, a grand total, and the observed district totals
given it. It checks:

- the SBBRMI density and gradient against a plain-Julia joint `MvNormal`,
  including a cell with an empty slice (log density 0);
- `Diagonal(v)` and `diagm(v)` both lowering to `diag_matrix(v)`;
- a covariance bound to a cell local against the inline spelling;
- the unit-level spelling against district sums precomputed as data;
- the RKBRMI density and native Enzyme gradient against the same Stan program.

`scan_vector_steps.jl` checks an observed `@scan` in a `@plate for` cell whose
response holds a vector at each time, `y[i][t] .~ Normal.(…)` over
`y::Vector{Vector{Vector{Float64}}}`, with subjects of different lengths. It
checks:

- the density and gradient on both backends against the analytic Normal
  oracle at three points, `mu` the only coordinate, and RKBRMI against the
  compiled Stan program;
- RKBRMI's emitted source: every seed and step dotted for vector entries,
  undotted for number entries;
- the pointwise terms: RKBRMI's `y` nested by subject, time and margin,
  SBBRMI's `y_likelihood` one term per subject and time, and `y_gen` one draw
  per observed value;
- RKBRMI's refusal of a joint law per step;
- one entry observed outside a `@scan` (`y[i][1] .~ …`, `y[i][1] ~ …`): the
  density and gradient on both backends, RKBRMI's emitted source, SBBRMI's
  `y_likelihood` one term per subject (margins summed) and RKBRMI's pointwise
  `y` one entry per subject;
- finite draws of every entry in every subject's trajectory when SBBRMI
  omits the response.

With the response omitted on RKBRMI, the draws must match an independent
simulation with the same random stream. The cases include different numbers
of margins across subjects and a single dotted entry outside a scan.

Run it with `julia --project=test test/scan_vector_steps.jl`.

`plate_scan.jl` also checks omitted series in a plate over `groups(...)`.
It compares `AR1Normal` with and without recorded times and an inline
`@scan`. The tests check the measured density, generated trajectories,
totals on the original and new rows, and reuse of a supplied trajectory
when the gaps between times differ.

`scan_deterministic.jl` checks assigned cell recurrences against independent
Julia densities and finite-difference gradients, native Enzyme Reverse, and
compiled Stan. It covers a stock with inflow and smoothly bounded outflow,
coupled carried arrays, vector entries, step locals and a data-only ternary, model-scope and
cell-local computed inputs, and counts observed at gathered days. The bounds
include a literal, a supplied integer and a per-cell data length. It also
checks that deterministic states add no parameter coordinates, the bound RK
graph retains a scan inside a plate, and inputs remain unchanged.
Run it with `julia --project=test test/scan_deterministic.jl`.

`model_scope_scan.jl` checks a `@scan` stated in the `@brm` block itself:
the printed source, one RK scan at model scope in the bound graph, RK log
densities and Enzyme Reverse gradients against independent Julia densities for
one and for two coupled carried arrays (with a step local), a literal seed and
bound read in a plate, compiled Stan densities and gradients, the descriptor,
and the refusals of `~` and malformed blocks. It also checks each response
family at a carried array itself against its oracle on RKBRMI, including
`Poisson`, `Bernoulli` and `Binomial`, which ReactiveKernelsPPL before 0.1.401
read on the link scale (snag `rkppl-linked-fam-7ae83008`).
Run it with `julia --project=test test/model_scope_scan.jl`.

`horseshoe_shared_scale.jl` checks that several `effect(mu, x) ~ Horseshoe(...)`
coefficients of one predictor share one global scale on both backends, for
equal, different and data-field scales. RK density and gradient equal an
independent density written with Distributions, and the compiled Stan program's
at the same coordinates.

`hidden_markov.jl` checks `y[s] ~ HiddenMarkov(initial, transition, emissions)`
in a plate cell. The Julia law is checked against the sum over every state path
(per-step emissions and transitions, log weights, mixed families). The four
models of the learnbayes.se HMM notebook (switching, softmax emissions, several
sequences, hierarchical) at K = 3 are checked on both backends against that law:
SBBRMI's density without Jacobian, per-sequence pointwise values, gradients and
forward draws; RKBRMI's per-sequence pointwise values, native Enzyme gradients
and printed replay. Emission spellings (broadcast, comprehension, listed laws,
log weights, per-step emissions, Poisson) also check compiled-Stan and native
density and gradient parity. A last set pins the shape of RKBRMI's log-emission
matrix: a law read whole per state (`eachcol`, `eachrow`, a listed law) is a
plate over the steps per state, so RK builds it once per state; a law read per
entry (`Normal.(mu, sigma)`) keeps one plate cell per (step, state).

`ranef_repeated_blocks.jl` checks independent plain random-effect terms on
the same grouping and joint terms sharing an explicit ID. It covers scale
fanout, scalar defaults, categorical coding and replay, stratified blocks,
interleaved predictor columns, correlation ambiguity, printed RK replay and
compiled Stan/RK density and gradient agreement. Run it with
`julia --project=test test/ranef_repeated_blocks.jl [filter...]`.

`fixed_ranef_scales.jl` checks random-effect scales and correlations held at
known values, `sd(lp, ID) = value` and `cor(:, ID) = R`. It covers:

- parsing, `priors_of`/`merge` composition and the refusals;
- SBBRMI emission and stanc acceptance for mixed, all-known, correlation-only,
  one-margin, Student-t, `cv_groups` and `@plate` models;
- BridgeStan densities: each known model equals its sampled twin evaluated at
  the known values, up to exactly the twin's prior density of those values;
- RK/Stan coordinate transport with density and gradient parity;
- `population_draws`, `reprocess(...; resample_groups=...)`, an
  omitted-response prior program, descriptors, descriptions, the NLME refusal,
  and the adaptive-centering description of known-value blocks, Student-t
  included.

Set `BRM_FIXED_RANEF_RUNTIME=0` to skip the compiled-model sets.

`hsgp_intercept_projection.jl` checks `hsgp(x...; orthogonal_to=:intercept)`:
- every basis column centered over the term's rows, for two raw axes
  (isotropic, anisotropic, an explicit `domain=`) and over the masked rows of
  a `rows=` term, with the fitted projection recorded;
- frozen SBBRMI replay evaluating the training projection on a subset of rows
  (`:linear` too), and `freeze_constants=false` re-fitting it;
- `by=g` projected within each level (decision 15hn91t), with and without
  `cor=Omega`, with a per-level amplitude (`log(sd(hsgp(...))) ~ 1 + (1 | g)`),
  with `rows=`, and `:linear`: each group's basis is its raw
  basis minus that group's column means (and orthogonal to its `1` and `x`),
  one projection per level is recorded, a frozen replay over a subset of the
  groups keeps each level's projection, and a fresh replay re-fits it;
- a model-derived axis centered in Stan (`brm_hsgp_center_columns`);
- the refusals (`anchor=`, `:linear` over two axes, an unknown value, a
  projection fitted on no rows, a group with no row in `rows=`) and the
  description of the projection (per group for `by=`);
- RKBRMI density and gradient equal to SBBRMI (BridgeStan) through the
  coordinate transport, including a field that multiplies a positive weight
  and the grouped models above.

Set `BRM_HSGP_PROJECTION_RUNTIME=0` to skip the compiled parity sets.

`level_correlation.jl` checks correlated levels of a grouping factor:
`gr(g; cor=Omega)` and `hsgp(x...; by=g, cor=Omega)`, with a declared
`Omega ~ LKJCholesky(K, eta)` or a known data matrix. It covers:

- SBBRMI emission and stanc acceptance;
- the descriptor, the generative plan and the description;
- refusals of wrong shapes;
- the SB density against a hand-written raw-Stan intrinsic-coregionalisation
  program;
- RK density and gradient equal to SB, through `brm_coordinate_transport`,
  the grouped HSGP included;
- `brm_ranef_draws`' `level_cor`, and replay.

Combinations not implemented yet are `@test_broken`. Set
`BRM_LEVEL_CORRELATION_RUNTIME=0` to skip the compiled-model sets.

`grouped_hsgp_transport_readers.jl` checks that an RKBRMI fit of a grouped
multigroup HSGP, `hsgp(day; by = site, cor = multigroup((site_x, site_y); k))`,
is read by the multigroup readers through `brm_coordinate_transport`: a daily
panel with `|ID|` random effects, a per-site residual SD and AR(1) residuals in
a `groups(site; order = day)` plate. The transport pairs every coordinate
(RK density, gradient and physical values equal to BridgeStan's), and
`brm_svi_fit` draws mapped to Stan's constrained names give
`brm_multigroup_coherence` ranges and `brm_multigroup_field` values equal to
RK's own length scale, spatial scale and term value. Snag
`read-brm-svi-fit-bb7a9be0`.

`level_correlation_hyper.jl` checks per-level amplitudes and length scales
(the hyper-predictors `log(sd(hsgp(x))) ~ 1 + (1 | g)` and
`log(length_scale(hsgp(x))) ~ 1 + (1 | g)`) on a grouped HSGP with correlated
levels, `cor=Omega`, `cor=multigroup(Omega, tau)` or
`cor=multigroup((x, y), lambda; k)`: SBBRMI emission and stanc acceptance,
one- and two-axis terms, the refused per-level length scale under either
`multigroup`, descriptor, description and replay, the SB density against
hand-written raw-Stan programs, and RK density and gradient equal to SB. The
same `BRM_LEVEL_CORRELATION_RUNTIME=0` skips its compiled-model sets.

`sd_prior_input_names.jl` checks that a scale prior's caller scalar may share a
name with a binding of the submodel the prior is merged into, such as `tau` in
`sd(:, ID) ~ Exponential(tau)`. It covers Gaussian, general-family,
per-margin, centered, `cv_groups` and Student-t blocks, smoothing scales, and
the completion submodel of a split block. Each spelling must emit exactly the
Stan program of a twin whose scalar is called `lam`; the twin must pass stanc.

`model_family_composition.jl` checks composing a family of related models
without string templating:

- `optional(<address>)` priors: every address class is dropped when the model
  lacks it, and the result is byte-identical to the plain twin on SBBRMI and RK;
- the typed builder: `brm_columns(builder)` equals the descriptor's columns, and
  `merge(builders...)`, `Expr` composition and `show(builder)` work;
- source views: `show(::BRMI)` prints the authored statements, and the printed
  source re-parses to the same Stan program;
- `String` categorical columns on both backends, with stanc acceptance and a
  BridgeStan density matching the integer-coded twin;
- order-free structural `merge`, and the refused `effect(<unknown predictor>, :)`.

`builder_without_eval.jl` checks `brm(source; mod)`, the builder of a runtime
`Expr` that evaluates no code, and `merge` of builders, which goes through it:

- nothing is defined (the world counter does not move), against the
  `Core.eval(mod, _brm(expr))` control, which defines a method per model;
- the same model as the compiled builder: equal BRMIs, byte-identical Stan and
  data, family members and split fragments, and a sweep of every `@brm` block
  of a list of test files (`BRM_BUILDER_SWEEP=all` sweeps every file,
  `BRM_BUILDER_SWEEP=a.jl,b.jl` names files);
- the Julia of `constant(expr)` evaluates as compiled code would, and
  definitions and mutation are refused;
- fragments a package defines compose in another package's precompile workload,
  where the evaluating route fails with "closed module".

`image_programs.jl` checks that Julia's internal `Profile` loader, where
available, produces no BRM package-callback error. It checks ordinary loading
afterward and that a precompiled package's model entries are found and
registered only once.
Run it in a fresh process:
`julia --startup-file=no --project=test test/image_programs.jl`.

`shadowed_call_head.jl` checks that a formula call whose head is bound to a
value that cannot be called is refused when the model is built, through `@brm`
and `brm(source; mod)` with the same message: a module variable named like the
`censored` wrapper or the `Normal` family, a local of the code around `@brm`,
and a qualified `M.name` head. The message names the call, where the head is
bound and what it holds, and, when BRM binds the name, the shadowed binding and
the rename and qualify remedies. As controls, the unshadowed module and the
qualified `BayesianRegressionModels.censored(...)` call build the same Stan
program, and a callable struct passes. It needs no Stan compiler.

`kernel_population_lp.jl` checks per-subject linear predictors without a random
effect (a typical value plus covariates) read as `x[i]`, beside a random-effect
predictor and in a no-random-effects panel, against an independent density
oracle with finite-difference RK gradients and matched BridgeStan coordinates.
It also covers a panel whose cell slices only such predictors and the refusal of
one declared on another row axis. A predictor whose only covariate is a string
categorical (`Vector{String}` or a string-leveled `CategoricalVector`) needs no
zero `offset(...)` witness: its Stan and RK densities equal the witnessed
twin's on both spellings.

`string_categorical_coordinates.jl` checks `brm_population_effect_coordinates`
for a predictor whose categorical column is a plain `Vector{String}`, in a flat
and an `@plate` model. `Intercept` and the column address resolve to the same
result shape as a `CategoricalVector` column. A `CategoricalVector` point
carried to the String model through the resolved coordinates gives the same
pointwise log likelihood, and the same point with two levels swapped does not.
It also covers exact totals, cell-mean coding, and `brm_start` against the RK
start.

`zero_element_coordinates.jl` checks `brm_output_coordinates` on carriers with
no elements: a one-level treatment factor's contrast vector and a one-level
ordinal outcome's thresholds return `Int[]` and carry `dims == (0,)`, every
unconstrained BridgeStan name has exactly one sampled owner, and a carrier
that owns elements but is absent from the names, or whose `dims` are
unresolved, still fails closed.

`output_predictors.jl` checks `BRMOutput.predictors`, `term` and the
population-level `component`s: every term family, a column used by two
predictors, a shared `|ID|` block listing both predictors, R2D2 and horseshoe
priors, exact totals, S2Z and stratified blocks, all found through
`brm_outputs(d; predictor=, term=, component=)`. Its compiled half resolves
every address back to its own output through
`brm_population_effect_coordinates` and `brm_term_coordinates`, and checks that
grouping by predictor reaches every sampled coordinate. Set
`BRM_OUTPUT_PREDICTORS_RUNTIME=0` to skip the compiled half.

`descriptor_component_parts.jl` checks that the parts of a component call
carry the same `component`, `predictors` and `labels` as at model scope. It
covers a record member's own `(1 | g)` block with an `sd(...)` prior, the same
block present in only some members, a member with three blocks, and plain
calls. Each is found through `brm_outputs(d; submodel=…, component=…)`. Its
compiled half reads constrained draws through those labels alone and checks
that a block's effects equal its scale times its standardized draws, and that
each row's contribution is its level's draw times `exp(log_scale)`. Run it
with `julia --project=test test/descriptor_component_parts.jl`.

`descriptor_trace_reuse.jl` checks that `ranef_blocks(d)`,
`brm_ranef_sd_coordinates` and `brm_ranef_draws` read the descriptor's own
traced program: a copy of the descriptor whose plan holds no traceable program
answers each query identically, in a fitted and in a prior program, while
`ranef_blocks` on that plan fails.

`transform_constants.jl` checks `brm_transform_constants`, the fitted
`center`/`zscale`/`standardize` constants. On SBBRMI each record reproduces the
model's transformed Stan data bit for bit, follows frozen and refitted
`reprocess`, and reports an `mi(...)` column's observed-only fit under the
coefficient's name. On RKBRMI the records equal the graph's own transformed
values, a frozen replay keeps them, and an `&` operand is refused by name.

`generated_names.jl` checks the names of formula terms over expressions
(`zscale(log(w))` is `zscale_log_w`): the spelling of each kind of expression,
the same names and emitted programs for one function defined in two run-time
modules, priors written on the names, and the refusal of a name that also means
something else, in both term orders. All of it runs on SBBRMI and RKBRMI.

`formula_reductions.jl` checks `sum(x)`, `mean(x)` and the other whole-value
reductions in formula terms: the compiled Stan and RK densities equal those of
the same model over columns computed by hand, a replay reduces the new data, a
reduction alone is refused as a term, and a transform of an `mi(...)` column
fits the right constants.

`plate_index_into.jl` checks `indexin(idx[rows[i]], target[i])`, an index
vector into another grouping's entries: the per-subject positions equal
hand-rebased pre-grouped columns on BridgeStan and RK,
`something.(indexin(…), 0)` keeps `0` as "no index" while plain `indexin`
refuses it, `reprocess` rebases new data again, and an index that leaves its
subject or the target vector is refused, as are bindings with different labels
or an `order`.

`dose_axis_operation_gather.jl` checks a predictor read only at the doses of an
operation stream, declared over the dose vectors and placed onto the subject's
operations in the cell, `vcat(0.0, log_F[doses[i]])` read at
`something.(indexin(op_dose[events[i]], doses[i]), 0) .+ 1`. Its BridgeStan and
RK density and gradient equal the same model on the operation stream with its
read rows filled, with a subject that has no doses. A frozen `reprocess` onto a
new schedule gives the same density on RK and the same HSGP basis rows at the
doses on Stan, and both backends replay onto new subjects. Both models have
complete scientific descriptions.

`plate_empty_axis.jl` checks a `groups(group => labels)` binding over an empty
`group` vector: a formula LP, a data vector and an observed response (against a
cell expression or a collected output) each give every cell an empty slice. Each model's BridgeStan and
RK density and gradient equal a twin that never reads the empty axis.
`reprocess` moves the same Stan program onto data with rows and back,
recomputing the row count of a declared axis that sizes an intercept-only
predictor, and a missing group label is still refused. It also checks a plate
with no cells at all, over `groups(g)` or `groups(g => cells)` with an empty
column: each backend's density and gradient equal an independent formula for the
priors, with the prior scale from data or written as a literal, and SBBRMI emits
the same program as with rows and replays between the two in both directions.

`hsgp_empty_axis_gather.jl` checks an HSGP with an explicit `domain=` (and a
periodic one) over an axis with no rows, gathered per subject through
`ragged(drift, d_subject)` over an empty group: each model's BridgeStan and RK
density and gradient equal a twin that declares the same term but never reads
it, and `reprocess` moves the Stan program onto data with rows.

`hsgp_constant_axis.jl` checks that a fresh HSGP fit refuses a constant axis at
every row count, including those whose computed mean rounds an ulp away from
the axis value, on the shared fit, a fresh
`SBBRMI` build and a `freeze_constants=false` reprocess. A frozen replay keeps
the fitted interval on that axis, and an explicit `domain=` fits it fresh.

`plate_ragged_omitted_response.jl` checks a censored ragged observation inside
`@plate` with its data column bound, omitted, and reprocessed. It requires the
StanBlocks revision pinned by `setup_env.jl` and checks the public flat
predictive segments, bound pointwise likelihood, and refusal of a missing
non-response ragged input.

`predict_new_levels.jl` predicts rows of an `SBBRMI` fit that name fitted and
new group levels together. Fitted levels keep their effects, new ones are drawn
for every posterior draw, rows that are new in the same groupings equal the
replay and transport written out, and a new level of a grouping that
`new_levels` does not name, or a divided `@plate` cell, is refused.

`prior_constants_replay.jl` replays priors whose constants are data on `SBBRMI`,
with the fit's constants and refitted.

`s2z_omitted_response.jl` checks `s2z_groups` when a response is omitted. A
predictor that no observed likelihood reaches keeps its block conventional, in
generated quantities. It covers an intercept-only predictor, a grouping that a
reached predictor shares, and an omitted `@plate` response. Each program
matches its conventional or renamed-grouping twin, and the sampled BridgeStan
density equals that of `prune_responses` of the same model.

`omitted_plate_observations.jl` checks the grouped `pk_conc[i]` spelling with
an omitted censored response and a joint QT likelihood. It checks the
predictive descriptor and a finite generated draw above the censoring floor.

`ragged_rowwise_arguments.jl` checks that SBBRMI evaluates a row-wise helper
(`addprop`) or elementwise arithmetic over a ragged plate or kernel result once
per subject when it is observed outside the cell. The observation never reads
the helper over the whole flattened result. It checks BridgeStan density and
gradient parity with the in-cell spelling. For a response observed in the cell
through a binding it also checks the omitted response, its replay, and the
predictive segments. For the
model-scope form over pre-grouped data (`y ~ censored(Normal(loc, addprop(loc,
…)); lower=lloq)` with `y` omitted, and its uncensored twin) it checks the same
observation statement, an argument plate over the plate result's own cells,
predictive segments before and after `reprocess`, a finite BridgeStan draw
above the censoring floor, and that a bound `qt` beside the omitted `y` has
exactly the `qt`-only model's coordinates and density.

`omitted_censored_response.jl` checks a flat `y ~ censored(Normal(mu, sigma);
lower=lloq)` with `y` omitted: the warning, the observation role, the
`y_gen`-only output, the bound twin's predictive law, BridgeStan draws clamped
at `lloq`, and a fitted response beside it whose density equals the
uncensored twin's.

`omitted_discrete_response.jl` checks omitted responses with a discrete law.
A `BetaBinomial2` and a `Binomial` count with data trials and a `logistic`
mean give a `fixed_param` program drawing the fitted twin's law, within the
trials; an omitted literal `BetaBinomial2` matches its mean/precision pmf; a
fitted `Binomial` beside an omitted `BetaBinomial2` has the binomial-only
density. Products, `logistic`, `truncated` and the `Bernoulli`-type families
draw their bound twin's law, a continuous omitted response spells
`logistic` as `inv_logit`, and a `@plate` cell's `BetaBinomial2` has the
density of its `beta_binomial` spelling and lowers omitted.

`omitted_coarsened_response.jl` checks a coarsened explicit-threshold `Ordinal`
whose response is left out (snag `build-an-rkbrmi-caf6d77f`):
- the statement is a sampled declaration, not a formula predictor;
- with the response bound, each row adds its interval mass on SBBRMI and
  RKBRMI;
- SBBRMI's prior program is the same whether `hi` is bound or not, and its
  draws are the same at one seed;
- SBBRMI's predictive categories follow the uncoarsened law and are not capped
  by `hi`;
- RKBRMI emits the base `Ordinal`, reads no endpoint, and draws the same
  parameters whatever `hi` holds;
- a `@plate` cell's omitted response draws the joint prior on both backends.

Requires ReactiveKernelsPPL 0.2.123, the version that draws an omitted
`Ordinal`.

`omitted_interval_response.jl` checks response-omitted interval observations:
zero-dimensional joint prior draws, uncoarsened base-law moments, predictive
twins, retained row reads and scalar/dense/ragged bound shapes. It also checks
the observed interval mass and gradient, a fitted response beside an omitted
interval, bound validation, and the sole-term interval predictor spelling.
Requires StanBlocks 0.2.21; the bootstrap pins its published omission fix.

`truncated_low_mass_draws.jl` draws omitted `truncated` responses whose window
holds almost none of the base law's mass: a two-sided `NegativeBinomial2`
count class in [1, 9] and [250, 1e7] around a mean of 70, its one-sided tails,
and a `Normal` above 6 sd. Every draw lies in its window and follows the exact
truncated law (pmf and mean from Distributions). It needs StanBlocks 0.2.6 or
later, whose `truncated` draws invert the base CDF on the window.

`rk_periodic_hsgp_graph.jl` checks the periodic HSGP basis, anchors, row masks
and length-scale floor against the former native helper: exact bases and
floor/mean agreement within floating-point rounding. It requires RK 0.1.198
for callable arguments in JAX data-preparation helpers. With `RK_JAX_PYTHON`
and `BRM_JAX_REQUIRE=1`, it runs the emitted module in Python and compares
eager and jitted densities and gradients with native Enzyme, including JIT
calls with the prepared data passed as arguments. Each module must have an
empty `UNTRANSLATED` map. One module evaluates several row counts, harmonic
counts, periods and anchors; the single-harmonic case is checked separately. It accepts
testset filters `plain`, `anchored`, `masked` and `single harmonic`, for example
`julia --project=test test/rk_periodic_hsgp_graph.jl anchored`.

`adaptive_multiaxis_hsgp_centering.jl` checks online adaptive centering of
two-axis squared-exponential HSGPs: isotropic (one length scale every axis
reads) and `iso=false`, ungrouped and grouped, beside a shared random-effect
block. Each cell's spectral scale is pinned against BridgeStan's constrained
hyperparameters, and the wrapped non-centered model at `c = 1` reproduces the
density and gradient of the compiled `centeredness=1.0` twin.
`hsgp_coordinate_draws` returns the same log scales on those draws.

`benchmark_emission_latency.jl` reports package loading, first model construction,
first RK artifact emission and repeated calls separately, including compiler time,
allocation and garbage collection. It uses independent synthetic regression and
ragged panel examples, with unchanged cold/warm artifact source checks. Run each
case in a fresh process; there is no timing threshold on a shared host:

```sh
julia --startup-file=no --project=test test/benchmark_emission_latency.jl regression
julia --startup-file=no --project=test test/benchmark_emission_latency.jl panel
```

A second argument saves the complete artifact and printed source for comparison
across revisions, plus a source copy with location nodes removed so checkout paths
do not affect the comparison. Dependency pins, Julia version and host load should
accompany timing reports; package-image rebuilding belongs to the separate
loading phase.

`benchmark_emission_breadth.jl` measures compiler work across many independently
named but structurally identical BRMs. The names deliberately give each model a
different `BRMI` carrier type while the statistical work stays fixed, exposing
planner or emitter specialization that grows with corpus breadth. It reports RK
artifact and StanBlocks construction separately, then repeats the first model as
a warm control. As above, compare cumulative compiler time and allocation from
fresh processes on the same host; the script has no shared-host timing threshold:

```sh
julia --startup-file=no --project=. test/benchmark_emission_breadth.jl 12 both
julia --startup-file=no --project=. test/benchmark_emission_breadth.jl 12 rk
julia --startup-file=no --project=. test/benchmark_emission_breadth.jl 12 sb
```

`rk_planning_specialization.jl` pins the same property without timing. After
one warm member of a value-route family (caller-owned submodel, ordinary
callable assignment, grouped, population and log-scale predictors), building
another member, emitting its RK artifact and building its kernel must not
compile any BRM method, or generic method over BRM values, whose signature
names that member's operations. Only constructing the model's own
`NamedTuple`, `BRMI` and `RKBRMI` may. It records compilation with
`jl_dump_compiles` and also checks that the reused compilation emits the same
program up to the names. A second testset builds a member whose submodel
callable differs, so its expression types are new throughout (a named column
embeds its definition): the source walkers that collect data, references,
target axes, roles and additive terms must still reuse their compilation, while
constructing the member's values, the caller-owned hook and the prepared
representation may specialize:

```sh
julia --startup-file=no --project=test test/rk_planning_specialization.jl
```

`precompile_workload.jl` builds the model of the opt-in precompile workload
(`ext/rk_workload.jl`) at run time. The preference is off in this environment,
so this is the only place where a change that breaks that model shows before an
environment that switched the workload on fails to build its image.

`rk_load_invalidation.jl` compiles the lowering of a model in a fresh process,
loads LLVM.jl and JSON.jl and checks that the compiled code is still valid. A
copy of part of a vector with an abstract element type makes it fail, and so
does `x[2:end]` on a value of unknown type. It checks BayesianRegressionModels'
own part always, and the whole lowering from ReactiveKernels 0.2.236 on. It
then adds methods to the functions a model or BRM's StanBlocks extension
extends (`_rk_observation_source!`, `_rk_callable_source!`, the `_loaded`
functions of `src/stan_vocabulary.jl`), one at a time. A caller that does not
go through `Base.invokelatest` makes it fail, naming the function.

## NLME estimators

`nlme_connected.jl` checks explicit `unit_partition=:connected` with generic
Gaussian models: structural transitive connectivity, dormant branches and zero
coefficients, indivisible joint observations, exact likelihood/gradient and
prior accounting, complete-unit SVI minibatches, optimizer continuation,
streaming membership checks, and a Laplace marginal against an analytic
Gaussian marginal. `nlme_connected_fit.jl`, in the NLMEEstimation scratch
environment below, checks repeated covariance families, protocol agreement,
start transport, scientific labels and empirical Bayes modes against the
analytic conditional Gaussian, plus a short SAEM call. Neither rewrites the
authored model or uses numerical derivatives as an oracle.

`nlme_laplace_coloring.jl` checks the whole-model Laplace's structural
coloring on connected units: a unit of subjects that all read one hub subject
needs the same few colors at 5 and 13 subjects, and on hub and chain units with
Gaussian and Poisson cells the colored unit Hessians, Laplace values and
gradients match the same problem under the position coloring. A pattern cut
short of the cells' reads is caught by the first assembly's check, which warns
and falls back to the position coloring. Subjects no cell couples, and the
strict partition, keep the position coloring.

`nlme_joint_start.jl` checks a complete NLME estimate against the same
BRMI's compiled Stan model: non-unit covariance and natural subject effects
round-trip through Stan's unconstrained coordinates, fixed/free indices
partition the full vector, subject labels are checked, and a direct coordinate
copy is shown to be a different physical point.

`nlme_conditional.jl` conditions that compiled model, and the RK program of
the same BRMI, on a checked start for flat, fixed-shared-HSGP and nested
models: values, gradients and Hessians equal the full target's at the embedded
point restricted to the subject draws; the RK and Stan problems agree on free
gradients and log-density differences at the same physical points; fixed
coordinates survive every evaluation and short WarmupHMC runs on both
backends; provenance names each free draw's subject and nested unit; and
mismatched or tampered starts and foreign backends are refused. It runs in the
test environment above.

`nlme_view.jl` pins `brm_nlme_view`, lockstep evaluation
(`brm_nlme_loglikelihoods[_and_gradients]`), and single-subject cell
evaluation (`brm_nlme_loglikelihood[_and_gradient]`) against an independent
oracle with analytic η gradients. It also compares the deprecated
`kernel(...) do` spelling with the indexed cell's partition, likelihoods and
η gradients. The single-subject test checks that
value and gradient allocations stay flat when unrelated subjects grow from
3 to 9 to 27. A response observed in the cell through a `groups` binding,
including a left-censored one with a per-row limit and an `addprop` scale
beside another in-cell observation, has the same single-subject cell, checked
against independent oracles. Both joins keep one subject's work flat at 81 and
243 subjects; the censored join's `addprop` scale is written by the kernel's
plate, so its cell does not run the kernel for every subject. A completed
covariate's observed entries join their subject's cell.
Flat-row grouped models retain lockstep evaluation and refuse
the single-subject method by name. A model whose closed form has no value at
the zero unconstrained point is prepared: `brm_nlme_model` runs it at the unit
point with θ and σ at their prior medians (`m.prepared`), and its subjects'
likelihoods equal a written-out oracle. A response the data omit does not
decide whether a model has the Gaussian observation model FOCE needs: with an
omitted Poisson or Normal response, in a structural plan, beside a derived mean
and inside a plate, the observations, moments and η Jacobians are those of the
model without it, and a measured Poisson response removes the observation
model. A response that compares two subjects' rows ties them together only
when the fit observes it: left out of the data, or completed by an `mi()` that
nothing reads, it leaves the view, likelihoods and gradients of the model
without it, while a measured or partly measured one is refused. A measured
contrast whose rows stay within one subject, written inline as
`mu[first_row] .- mu[second_row]`, has the view, likelihoods and gradients of
the same gathers named first, and adds to that subject's likelihood alone. It
runs in the test environment above.

`nlme_component_blocks.jl` checks that `brm_nlme_view` reads a random-effect
block declared inside a function-style component call (`kin ~ kinetics(subject)`
with `(1 | pk | subject)` in its body) as the same block at model scope, over
the column the call passes. A model whose subject block and a crossed device
block are declared in components has its model-scope twin's partition under
the calls' paths, except that the components' population coefficients stay
shared latents; its lockstep likelihoods equal the twin's at the same point and
the full RK density, with η gradients, and its SVI split is the RK target. A
component grouping named nowhere is refused by name; either grouping can be the
units. A nested call through a renamed input composes paths and names, the
blocks' scale laws read the calls' own data for prior-median starts, and
`brm_nlme_estimates`, `brm_svi_fit` with connected units and
`brm_nlme_joint_map` (a compiled Stan model and a checked full start) read the
blocks. It runs in the test environment above. Snag `nlme-view-does-n-4a5e64ce`.

A single-level treatment-coded factor owns no packed coordinate: `nlme_view.jl`
checks that such a model has the partition, likelihoods and η gradients of the
same model without the factor, on flat rows and in a `@plate for` cell, and that
a declaration the layout does not hold at zero length stays an internal error.
`nlme_fit.jl` checks `check_protocol`, SAEM and the named estimates on those
models, and `nlme_conditional.jl` checks RK and Stan parity of their conditional
targets.

`nlme_monotonic_cell.jl` reads a `mo()` or `mo1()` term in a subject's `@plate`
cell through `groups`, as a bare term, beside a population block and as a joint
block over two predictors. RK prepares each strictly with the subjects' effects
declared partitioned, and the level table, which has no row form, is computed
once per population point. Cell values and full partition gradients match the
whole model's pointwise densities and central differences, and no subject reads
another subject's effect. `brm_nlme_model` matches the same reference. A planned
sparse Laplace problem integrates the subjects' effects past the same term, one
component per subject: its value matches a Laplace marginal computed from the
whole model's density, and its gradient matches central differences. It runs in
the test environment above.

`rk_batched_field_cells.jl` checks a paired Fourier field with channel mixing written as array cells (BRM todo `07y7ghy`, from RK snag `plate-of-per-row-d1b4ed43`). The cell is `phase = frequency_t * (coordinates[s] ./ lengths)`, then products of shared coefficient matrices with `cos.(phase)` and `sin.(phase)`, then `correlation * raw`. It is checked against the same field written with one `@deffun @juliacompat` call per row, on three counts:

- RK gives both the same coordinates, density and native Reverse gradient.
- RK plans the array cell's plate as matrix products (log group `:plate_batching`) and the per-row plate as a cell loop.
- SBBRMI's compiled Stan density and gradient equal RK's.

ReactiveKernels batches plates from 0.1.127 (RK `fa3deb83`). Below it the batched-plan check is `broken`; this environment's RK pin `1c40ad337` (RK 0.1.198) requires it. Everything else passes on both. Each spelling rule in the file's header was found by a refusal. It runs in the test environment, about 3 minutes on one CPU.

`rk_plate_invariant_output.jl` checks an RKBRMI `@plate` output whose cell reads
no per-index value, `decay[g] = exp(log_a)`, over three cells (BRM snag
`retained-pointwi-fa27bc37`). At model scope `decay`, `sum(decay)` and
`length(decay)` see every cell, and the likelihood matches `Distributions.logpdf`.
A second plate reads `decay[g]` per subject. Its pointwise densities match the
same oracle. Its whole-model density and native Reverse gradient match a
model-scope `fill` of the same values and central differences. `brm_nlme_model`
gives each subject's likelihood and η gradient. A one-cell binding is the
positive control. ReactiveKernelsPPL fixed the shape in 0.1.129 (RK `b6196f114`,
ReactiveKernels snag `plate-output-of-c4a0ca87`), which this environment's RK pin
`1c40ad337` (RKPPL 0.1.162) carries. On older RKPPL the output is one number. There
the three-cell checks are `broken`: a later `decay[2]` raises a `BoundsError`,
and `sum` and `length` return one cell's value. The one-cell count, total and
likelihood pass on both. Its `decay` is `broken` there too, because one number is
not a one-entry array. It accepts
testset substring filters; about 5 minutes warm on a Linux fleet host.

`nlme_nested.jl` uses a public synthetic model with interleaved observations
and 1, 2, and 3 nested units per subject. It checks explicit ownership,
compact η likelihoods and gradients against an independent Normal oracle,
the ragged NLME protocol, posthoc/SAEM smoke paths, a full Stan-start
round trip with reordered subjects, and the end-to-end chain from an SAEM fit
through `brm_nlme_joint_start` to WarmupHMC on the conditional Stan and RK
subject-draw targets. Run it in the NLMEEstimation scratch
environment described below.

`nlme_fit.jl` checks the prior-median default start against independently
computed medians (authored, default, truncated, hierarchical and `Flat()`
laws), keeps random-effect blocks without an ID independent, reads named
natural-unit estimates of a hand-set point (and passes them back as
address-keyed `inits`), and runs `brm_nlme_fit` with `empirical_bayes`,
`saem` and `focei` on flat and nested models. Run it in the NLMEEstimation
scratch environment described below.

`nlme_start.jl` reads complete RK and Stan points as NLMEEstimation starting
values with `brm_nlme_start`. It covers a correlated population-PK model and a
nested model with a correlated subject family, nested units and a shared HSGP,
in estimated and fixed shared modes, and a partial fit withholding one endpoint
of a shared block. Subject log-likelihoods sum to the RK
observation likelihood at the point, and `brm_nlme_joint_start` rebuilds the
same Stan point from the natural values. Initial estimates keyed by prior
address (`brm_nlme_start(m, inits)`) give the addressed θ, σ and Ω with zero
η, and `brm_start` on the joint map's Stan model gives the same point as
`brm_nlme_joint_start` of that start. Run it in the NLMEEstimation scratch
environment described below.

`nlme_two_stage.jl` checks one unit's conditional problem
(`brm_nlme_unit_problem`) on flat and nested models. Its log-density
differences equal the full RK model's at points assembled by `brm_nlme_draws`,
and its gradient matches finite differences. The file also runs
`brm_two_stage_fit` end to end, full-batch and minibatch, with a WarmupHMC
unit sampler, and checks that units sampled on several threads give exactly
the single-threaded draws. Run it in the NLMEEstimation scratch environment
described below, with `--threads` above 1 so the threading check exercises
concurrency.

`nlme_units_panel.jl` (test environment) reads a public synthetic regional
panel (`nlme_panel_fixture.jl`: regions ⊃ districts ⊃ municipalities and
district-years) as region units. It checks that a stratified
`gr(muni, by=sclass)` block is one covariance family per stratum, with every
municipality in its class's family and its region; that
`RKBRMI(...; completions=:noncentered)` makes each missing cell of an `mi(...)`
completion a unit draw in a family fixed at unit variance (and that the
default centred reading, whose law reads the regions' effects, is refused by
name while the fits' `@brm` entry lowers it non-centered; a Gamma law is
non-centered by its support transform, with the centred density and agreeing
lockstep and one-unit routes); that
district-year totals cells are attributed to the region owning their rows;
and that every region's unit problem differs from the full RK density by its
own unit alone, in value and gradient. It also checks each region's η Hessian
pattern (`BRM._brm_nlme_eta_sparsity(m)`, what `eta_hessian_sparsity` declares): it covers
every nonzero of the region's dense η-HVP block and leaves most pairs of the
region's effects out, and a flat model declares none.
`nlme_units_panel_fit.jl` runs NLMEEstimation on the same panel: the fixed
completion family (`NLMEEstimation.fixed_omega`), prior-median starts in every
stratum, the population prior's ω gradient against finite differences with a
fixed family present, stratified estimates by stratum, sparse η Hessians from
the declared patterns (`check_protocol` against η-gradient differences,
`NewtonEBE` by default, and `empirical_bayes`'s sparse Hessians equal to the
dense blocks less the prior precision; NLMEEstimation 0.1.3 or later), and a
timed `brm_two_stage_fit`. Run it in the NLMEEstimation scratch environment
described below; NLMEEstimation master needs Treebars `a2f9e41` or later,
newer than this environment's pin.

`nlme_grouped_hsgp.jl` (test environment) reads a grouped HSGP,
`hsgp(x; by=g)`, whose levels are the subjects: on a flat-row model and on a
subject plate that reads `hsgp(ecg_time; by=ecg_subject)` through
`groups(ecg_subject => subject)`, each level's basis weights are one fixed
family of unit draws in its subject's block, the length scale and amplitude
stay shared, and lockstep, single-subject and unit-problem densities match the
full RK density. It also covers a subject without a level (ragged blocks), a
hyper-predicted amplitude's `(1 | g)` effects as an estimated family, the
shared readings (levels that are not subjects, `cor = C`, a declared
`Omega ~ LKJCholesky`) and the refusal of labels that name only some
subjects. Its data and models live in `nlme_grouped_hsgp_fixture.jl`.
`nlme_grouped_hsgp_fit.jl` runs NLMEEstimation on those models: the weight
family in `NLMEEstimation.fixed_omega`, `check_protocol` on flat and ragged
layouts, the population prior's ω gradient beside the fixed family, and short
SAEM, FOCE(I) and empirical-Bayes fits read back by name. Run it in the
NLMEEstimation scratch environment described below. The lockstep and
unit-problem checks live in `nlme_unit_checks.jl`, shared with `rk_cdar.jl`.

`rk_cdar.jl` (test environment) checks `cdar(step; by=g, cor=C)` on RKBRMI:
RK density and gradient equal SBBRMI's at transported coordinates for
`cor = I`, a correlated `cor`, stated and known priors and a walk grouped by
the units, the RK walk equals an independent stationary recurrence, and the
printed source replays. Its NLME half reads districts nested in region units
(`nested_groups=(kreis=:region,)`): each district's innovations are a fixed
identity family in its region's block, `sigma` and `rho` stay shared, a `cor=`
within the units keeps that reading and one across the units keeps the walk
shared, lockstep and unit-problem densities match the full RK density, and
`brm_laplace_problem` and `brm_svi_fit` take the model. A frozen RK replay is
`@test_broken`. Its data and models live in `rk_cdar_fixture.jl`.
`rk_cdar_fit.jl` runs NLMEEstimation on the nested model: the innovation
family in `NLMEEstimation.fixed_omega`, `check_protocol` on the ragged layout,
and short SAEM and empirical-Bayes fits read back by name. Run it in the
NLMEEstimation scratch environment described below.

`nlme_crossed.jl` (test environment) reads a random-effect block over a
grouping crossed with the subjects (`shared_groups = (:class,)`, every class
in several subjects) as shared latents in θ: roles, the refusal naming a
grouping named in neither `nested_groups` nor `shared_groups` and the
refusals of a bad `shared_groups`, lockstep, single-subject and unit-problem
densities against the full RK density, the per-unit Laplace (row-structured
and whole-model) against the analytic Gaussian marginal, the minibatch SVI
split against the full RK target, `brm_nlme_estimates` naming the block for
every block form (plain, stratified, Student-t, level-correlated, known
scale) against the model's own predictor values, and a `car(...)` field,
whose edges cross the subjects, read as shared latents. Its data and models
live in `nlme_crossed_fixture.jl`. `nlme_crossed_fit.jl` runs NLMEEstimation
on them: the population prior against RK's prior and log-Jacobian queries,
prior-median starts of the crossed scales, a short `brm_nlme_fit(saem)` naming
the block, and a two-stage fit holding it at its stage-1 estimate. Run it in
the NLMEEstimation scratch environment described below. Snag
`crossed-grouping-39d39fcc`.

`population_grouped_hsgp.jl` checks the population and transport routes on a
grouped HSGP, `hsgp(t; by = g)`, whose weights `ranef_blocks` does not list.
It runs a shared trend, per-subject deviations with a per-subject amplitude
and a `(1 | subject)` intercept on one grouping column. `population_draws`
zeroes the weights and the amplitude effects with the intercept (BridgeStan:
the deviation is 0 on every row). `population_model` keeps the fitted
coordinates, agrees with it on everything the program computes, is
idempotent and survives `reprocess`. A grouping whose only effects are a
grouped HSGP is accepted. `transport_draws` copies the weights by level label
onto a model with a level dropped, and refuses a new or resampled level with
the `resample_groups` route. It also checks the ambiguity message for an
unqualified hyper-predictor. `BRM_PRED_RUNTIME=0` skips the compiled-model
sets.

`nlme_svi_sampling.jl` checks work-weighted batches by exact enumeration of
density and gradient expectations, including repeated draws, the alias
distribution, positive probabilities and bounded batch allocations.
`nlme_svi_weighted_iteration.jl` exercises the production optimizer against
an analytic target, including duplicate evaluation counts, reported visits,
and lazy local averages against averages of every iterate. It also checks that
a non-finite unit stops dense and structured factors under uniform and work
batches before any update, with an unpoisoned control run that does update.
`nlme_svi_workspace.jl` checks compact local layouts against independent dense
gather/scatter arithmetic and storage independent of the global dimension.
These three arithmetic scripts need only Julia's standard libraries.
`nlme_svi_units.jl` checks the bounded local Gaussian operators, exact
reparameterized gradients, linear allocation and checkpoint growth at fixed
rank, covariance preservation under coordinate reordering, and an independent
correlated Gaussian fitting oracle. It also checks a structured unit's own steps:
the default does not follow `unit_curvature`, controls saved before them keep what
they ran with, on an exact Gaussian with tight coordinates the default converges
where step 1 leaves the target (the control), and on one with low-rank covariance
the rank part at its default rate beats the best diagonal, where at the unit's whole
step it loses to it. It also needs only standard libraries.

`nlme_svi_unit_curvature.jl` checks a dense unit's step on an orthogonal design
(`unit_curvature = :orthogonal`): the design is d pairs at radius √d
under a uniformly random rotation; its Stein estimate is a quadratic unit's whole
curvature and its gradient and value the exact expectations; the full step reaches
such a unit's optimum within the trust regions; and, through the production run
loop, a prior scale that reads 32 units of 48 coordinates reaches its profile
optimum with the units' factors at theirs, where the single pair (`:pair`, the
control) leaves both off. Controls without `unit_curvature` keep the pair. The step
takes the estimate's positive part: on saturating rows, whose target has precision
exactly 1 off their span, the whole estimate (the control) has nearly symmetric
eigenvalues and falls below 0.01 where the positive part stays at 1 and reaches the
rows' stiffness; through the production loop, controls without `unit_positive_part`
keep the whole estimate, so an old checkpoint resumes as it ran. A direction whose
curvature lies below the factor's still widens, exactly on a Gaussian. About a
minute; standard libraries only.

`nlme_svi.jl` checks minibatch stochastic variational inference
(`brm_svi_fit`). The minibatch split of the RK target is checked first: the
global prior and Jacobian term plus every subject's cell term equal the full
RK log density and gradient, at a point with non-unit covariance. The scaled
batches of a partition of the subjects average to the full density and
gradient, and each subject's term equals `brm_nlme_unit_problem`'s density.
On synthetic Gaussian (intercept and slope) and Poisson (intercept) models
it compares the fitted draws with four NUTS chains: posterior means agree, and
the global coordinates' sds may be narrower, as variational approximations
are, but not wider. The split is also checked on a flat-row grouped model
(each row a cell of its subject), a nested model whose subject blocks have
three different lengths, and the regional panel of `nlme_panel_fixture.jl`
(nested units, non-centred completions and totals cells); the nested model's
fit is compared with NUTS too. Starts (prior medians, a packed point,
`inits`) and their refusals are covered as well. It runs in the test
environment above.

`BRM_JAX_REQUIRE=1 julia --project=test test/run.jl nlme_svi_device_kernels nlme_svi_device_slopes nlme_svi_sparse_globals`
checks the shared SVI equations in Julia and JIT-compiled JAX (set
`RK_JAX_PYTHON` to an interpreter with JAX). `nlme_svi_device_slopes.jl`
differentiates a kernel that calls `centering_control` and `carried_density`,
natively with Enzyme and in JAX, and compares it with the slopes the native fit
adds: dense and structured precisions, with and without coupling, and control
logits of ±Inf. The sparse window tests
cover ordered visits, the zero entropy correction, the provider's site
layout and exact continuation after a state transfer.

`nlme_svi_default_centering.jl` checks the fresh learned-centering default
against four-chain NUTS on public random-intercept toys with weak, strong and
unbalanced groups, and checks centered slice combinations and factor starts.
`nlme_svi_centering_algebra.jl` checks map derivatives, dense covariance transport,
the structured residual projection and the exact fixed-scale Gaussian population
width. `nlme_svi_centering.jl` covers eligible cells, grouped HSGP accuracy,
default/explicit parity, optimizer continuation and centered streaming with new,
absent and returning units. These files use the test environment above; the two
native-model files accept testset substring filters.

`nlme_svi_settling.jl` checks the settling stage between exploration and
polishing (BRM 0.2.242). Settling starts at the window where exploration's test
passed, both schedules explore identically to the bit until then, it ends on its
own test or at `settle_windows` (and `stages.settled` says which), and
`settle_windows=0` polishes straight away. A run stopped while settling continues
exactly, and a checkpoint whose controls predate `settle_windows` keeps the earlier
schedule. On an exactly Gaussian target with 32 tight globals every unit reads,
where q* is known, settling brings the returned factor closer to q* and its global
means within half an optimal sd (the earlier schedule: about one). About 6 minutes
warm, most of it the exact Hessian; it accepts testset substring filters.

`nlme_svi_device_state.jl` checks what a device runner reads and writes by name:
a unit's factor, the state out of a run and back into it, the iterate histories,
the problem's controls and scale rule, and the field order of the bound records.
Fits advanced through the state alone must equal the native ones. Most sets use an
analytic toy, the last two one small model. It accepts testset substring filters.

`nlme_svi_stationarity.jl` checks the bounded parameter-iterate guard: stationary
autocorrelated series, 1,000-coordinate multiplicity, slow drift, an unvisited
unit, exact thinning clocks, serialization, and marginal scales without a dense
low-rank covariance. `nlme_svi_stationarity_fit.jl` checks complete default fits,
exact continuation through all phases and in a fresh process, old-checkpoint
policy, and nonconvergence after a settling cap or budget-triggered averaging,
including continuation across that transition and a partial final window.
The diagnostics also reject moving coupling coefficients at constant marginal
widths, and checkpoint tests exercise nonempty global-unit coupling histories.
Both accept testset filters.

`nlme_svi_trend.jl` isolates the previous ELBO-only rule with `stationarity=false`
and `centering=nothing`. It checks exploration's trend test (BRM 0.2.264): on window
statistics alone, a rise too slow for two windows `patience` apart is read by the
slope over `trend_windows` windows, a stationary ELBO ends exploration where the
two-window test does in all but about 1% of seeds, and controls without
`trend_windows` keep the two-window test. On a non-centred step that every unit's
data pin (8 units, batch 4), the two-window stop ends at the 40-window floor with
the step's mean far off, and the trend stop explores on to within 1 nat of a
400-window run, both identical to the bit until the earlier stop. A checkpoint
continues on its own rule, and one whose controls predate `trend_windows` on the
two-window test; the keyword is validated and `GaussianBlockLaplace` refuses it.
It accepts testset substring filters.

`nlme_svi_heavy_tails.jl` checks what one extreme ELBO draw does to minibatch
SVI, whose estimate can have an infinite expectation with every draw finite.
With no bound, one gradient of 1e21 freezes its Adam coordinate (the control), and
with `_brm_svi_clip` that coordinate keeps its step. A coordinate that most batches
do not read keeps its scale under the `√(N / B)`-wide bound and loses it under a
tighter one (the control). `_brm_svi_window`'s `spread / W` is the variance of its
trimmed mean on Gaussian and skewed draws, and one draw moves neither. The stopping
test neither stops a rising fit nor hides a stalled one on an extreme draw, where a
test of means and variances does stop the rising fit.
A structured local factor's own Adam (above `unit_dense_limit`) is bounded the
same way, and a work-weighted fit (`unit_sampling=:work`), whose bound widens by
the batch's largest unit weight, keeps its globals moving on the same model.

`nlme_svi_rank_step.jl` checks `LowRankGlobal`'s exploration step
(`_brm_svi_exploration_global_step!`): two coordinates with scales 1 and 0.01
given the same gradient on their rows of Β move them 1 : 0.01, μ and ρ step
exactly as `_brm_svi_step!` steps them, and with no rank part the step is
`_brm_svi_step!` to the last bit. Its settling and polishing step
(`_brm_svi_polish_global_step!`) moves μ along a ridge even as the diagonal
scale shrinks, while a gradient across the ridge takes only the diagonal step.
The shared move stays bounded on restarting Adam with many coordinates or
aligned columns. With no rank part the step is
`_brm_svi_whitened_global_step!` to the last bit. In settling and polishing Β's
rows retain the `_brm_svi_rank_step_ratio` cap (0.2 at the defaults), and
a mean-field step ignores that factor. On `svi_gauss_model` (200 subjects, batches of
4), 15,000 iterations of exploration leave every global's sd below 1.2 times the
NUTS sd and its mean within one NUTS sd; with the absolute step (0.2.242 and earlier) one
sd read 1.53 times (2.30, 2.39 and 1.00 on seeds 2-4, against 0.66-0.86).

`nlme_svi_authored_factors.jl` checks the public RKPPL authored-factor API
and production SVI ownership. On a
six-subject model whose coefficient pair `z[2i-1], z[2i]` is read only by
subject `i`, and on a variant with hyperparameter-dependent Normal, Exponential
and Beta priors, it gives each pair (and each constrained coordinate) to its
subject, keeps the hyperparameters' priors global although every subject reads
them, and checks that each prior and Jacobian event lands in exactly one
bucket. At three nonzero packed points the bucket values and compact gradients
plus the likelihood equal the full RK sampler's value and Reverse gradient.
It then checks SVI's authored prior term (`_BRMSVIAuthoredPrior`): on the
strict subject units it equals the standard-normal split term by term, and
with the subjects also owning their coefficients the global term plus every
unit term equals RK's whole prior and Jacobian, with the units' reads of
`tau` carried in the globals' gradient. A `Dirichlet` simplex, one atomic
law and coupled transform, is refused once its two coordinates are given to
different units, as is a coordinate assigned twice, while the strict subject
units build with the simplex global. That needs RKPPL 0.1.72, which reports
the constant Dirichlet's own block as its support (snag
`ReactiveKernels/factor-support-r-2b8c2968`; 0.1.70 reported the whole packed
vector). It also checks the production ownership split, public fits and
draw packing. Run it alone in the test environment.

`nlme_svi_owned.jl` covers structural ownership through dormant branches and
zero coefficients, shared and prior-only coordinates, connected units,
explicit global promotions, optimizer resume and streaming absent/returning
units. Its density and native Reverse gradient oracle is the full RK sampler.
The dormant scalar/vector branch's ordinary Reverse needs Enzyme dogfood from
`0fa85df3` (repairs `74abe90` and `7ac58eb`, contained in the bootstrap's
`cecb571a`); earlier pins raise `IllegalTypeAnalysisException` there.
`nlme_svi_ownership_algebra.jl` isolates atomic-block and directed-prior
closure, including fixed coordinates and factors that own no coordinates.

`nlme_cell_latents.jl` checks `@plate` cell latents (vector and scalar) and a
component called in a cell on the NLME paths: their coordinates are
`:shared_latent` in θ, each unit's conditional likelihood is the likelihood
query's share and moves only with its own cell's latents, `shared_point` fixes
them, and the SVI split equals the full RK sampler's density and native Reverse
gradient. SVI gives a cell component's locals and a dotted cell latent's
entries to their unit (the latter from RKPPL 0.1.127, RK snags
`rkppl-dotted-pla-1629a747` and `dotted-cell-late-3789b8ea`); a `LogNormal`
cell latent's per-unit ownership is a `@test_broken` until ReactiveKernels reads
a transformed block per cell (RK todo `0sr6ilc`). A latent
whose law reads a per-cell model value is refused naming its rewrite, which
builds (RK todo `1olsblw`). Run it in the test environment; about 8 minutes on
one CPU.

`nlme_svi_atomic_partition.jl` checks a two-margin correlated soil hierarchy
with no trajectory parent. Its local atomic Cholesky parameter has one
packed coordinate but a two-by-two constrained shape. Both local ownership
and explicit global promotion must preserve the scientific grouping and
the full native density, Reverse gradient and authored-factor accounting.
Run this standalone script in the test environment.

`nlme_svi_running.jl` checks a prepared model's reuse of its target and workers
across calls (`diagnostics.target`), and `snapshot` / `snapshot_every` /
`snapshot_draws`, against a run on a fresh model that nothing observes.

`nlme_svi_combine.jl` checks `brm_svi_combine` and `brm_svi_fit(x; start)` from
fits on regional slices of a synthetic panel (subjects nested in regions, a
class grouping crossed with them): the prior projection against the closed form,
the product of sites against an independent oracle, informed and dropped sites,
units matched by label and carried to the combined hyperparameters (an exact
one-margin oracle with a mu-referenced intercept, and totals kept for
correlated, stratified and unit-held shared blocks, read back through the NLME
view), a global held inside two slices' units, frozen-replay slices, a low-rank
slice, a joint site's factor and its widening against closed forms, the between-slice
variance, slices that contradict each other in either product (the plain product as
the positive control), ridges that cross under priors they sit far from or of very
different widths and from fits that left them too narrow, the fallback when a joint
mean leaves what supports it, coordinates `exclude` leaves out (each start equals the
one from the same slices with those coordinates uninformed in every slice, joint sites
and carried draws included), the refusals, `brm_start` effects addressed by level on a frozen replay
that lacks some levels, slices whose scales differ 40-fold under a log link
(carried, the first window beats a cold start and the old copy), and that real
slice fits start the full fit near its optimum. About 15 minutes with loading
on one CPU; it accepts testset substring filters.

`nlme_svi_threads.jl` checks `brm_svi_fit(...; threads)` with real threads (run
it with `--threads=4`; it refuses to run without them). The state after every
iteration, whose Adam moments are the gradient trajectory, and the draws must equal
the one-task run to the last bit: through exploration and polishing, beside a thread
that allocates and collects, on nested blocks of different lengths, flat rows, a
low-rank global factor, the default random stream, a resume at another count and a
window fit. It also covers each worker's own samplers over shared read-only tables,
how a failing unit stops the tasks, the BLAS pin and the refusals.
`research/svi_threads/benchmark.jl` measures per-iteration time, GC share and retained
worker memory against `threads`.

`nlme_threads.jl` checks one-unit NLME calls from several tasks at once, which
take their own evaluators from the model's pool. On flat, plate and nested
models, the protocol's one-unit values, η gradients and population gradients,
called from every thread in shuffled order, equal serial calls to the last bit,
and the pool prepares more than one evaluator, and at most one per Julia thread
even when tasks holding one yield. On a Normal and a Poisson nested model, with
each set of families integrated, overlapping calls of the three Laplace hooks
equal serial calls to the last bit: serial calls share one Laplace problem, and
two calls that meet inside their evaluations hold one each.
`check_protocol(...; threads = true)` passes on a nested model. Seeded
`WarmupHMCNUTS(threads = true)` SAEM fits of a 24-subject plate PK model, and of a
Poisson nested model with its units integrated, give the same bits in child
processes with 1, 4 and N threads (`BRM_NLME_THREADS_N`, default 8). Over six
seeds the plate model's estimates agree with lockstep fits (`threads = false`)
within twice the lockstep fits' spread, and both recover the simulated
population values. Run it in the
NLMEEstimation scratch environment below (NLMEEstimation 0.2.5 or later) with
`--threads=4`; it refuses to run without threads.
`research/nlme_threads/benchmark.jl` measures a round of one-unit calls and paired
SAEM fits of both routes at the thread count it is started with.
`research/nlme_threads/unit_cost.jl` measures what one subject's one-unit value and
gradient cost against its share of the whole-cohort sweep, on a cheap plate PK model
and a joint model with a second response, and how much of it is RK's partition call
(brm-use nlme.md, "Subjects on threads"). Run it in the same environment.

`nlme_svi_laplace_plan.jl` checks structural eligibility for
`GaussianBlockLaplace`, including fixed HSGP fitting inputs, nonstandard
Gaussian coefficient priors, and named refusals for nonlinear expressions.
`nlme_svi_laplace_collections.jl` checks that outer Gaussian coefficients and
unit effects can be certified without an HSGP field, while scalar and
correlated Student-t collection members remain conditional. It compares
value-only queries with a small dense Gaussian oracle and rejects nonlinear
outer dependence or a member prior that reads an integrated predictor.
Neither certificate file prepares derivatives or fits a model.
`nlme_svi_laplace_collection_fit.jl` compares first-order precision actions and
antithetic joint scores with an independent dense marginal, including a member
that changes both the design and scale. Scalar and correlated Student-t cases
exercise serialized fitted carries, reordered windows, and exact interrupted
optimizer resume. These short fits check transport, not posterior accuracy.
`nlme_svi_laplace_carry.jl` and `nlme_svi_laplace_prior.jl` compare the
bounded common-factor carry and its conditional precision with small dense
Gaussian controls, including multivariate projection with a correlated
auxiliary core and exact covariance-symmetry validation.
`nlme_svi_laplace.jl` checks native mode, precision actions,
marginal gradients, numerical budgets, and reproducible public fits.
`nlme_svi_laplace_streaming.jl` adds frozen replay across new, absent and
returning units, checkpoint serialization, and identity refusals. Its short
fits exercise transport; posterior accuracy is checked separately by
`research/shared_field_laplace/public_acceptance.jl` against the retained
exact Gaussian-marginal reference. Run these files separately in the test
environment; the native file also includes the structural checks.
`nlme_svi_laplace_identity.jl` checks that requesting additional output draws
does not change the checkpoint, absent-unit marginals follow the updated
common factor, and within-unit coordinate order follows semantic identities.
The public acceptance and cost drivers share `public_fixture.jl`.
`public_scaling.jl` measures five predeclared size cases with fixed numerical
limits. `public_streaming_cost.jl` keeps the active window fixed and extends
only the absent Gaussian state; it checks identical active targets and
separately reports checkpoint copying, construction and serialization costs.
These cost controls do not establish posterior accuracy on larger panels or
across repeated windows.

`nlme_laplace.jl` checks the per-unit Laplace marginal (`brm_laplace_problem`,
`brm_laplace_draws`) against oracles written from the model equations: Gaussian
random-intercept and correlated intercept-and-slope models equal their analytic
marginals and that marginal's gradient; a Poisson random intercept equals a
per-unit Laplace formula from a scalar Newton search; and NB and binomial
gradients match fourth-order differences of the Laplace marginal. Laplace draws
of a Gaussian unit match its exact conditional, and importance-resampled
(`conditional = K`) Poisson unit draws match each unit's conditional mean and
SD by quadrature. It also covers a unit density that is not concave
everywhere, and the two kinds of population point that score `-Inf`. Every
oracle runs against both implementations, the row-structured
`BRMStructuredLaplaceProblem` these models get by default and the whole-model
`BRMLaplaceProblem` (`structured=false`); a panel of an NB2 count with
correlated effects, an NB2 count with a shape predictor and a binomial share
checks that the two agree in value and gradient, and a LogNormal model that
only the whole-model path takes it. An NB2 model with a monotonic effect and a
shape predictor, whose parameters are not affine in the population
coordinates, checks the structured gradient's pullback of both parameters
through RK against the whole-model gradient and differences. It needs
ReactiveKernels with `prepare_ad_third` and pullbacks over several WANT ports
(the test pin) and runs in the test environment above.

`nlme_laplace_history.jl` checks a nonlinear Normal cell with two conditional
modes. The generic and sparse targets return exactly the same density,
gradient and modes after either of two distant proposals. A scalar conditional
mode oracle checks the value, and finite differences check both population
derivatives. This checks independence from previous evaluations; the
approximation still uses one mode.

`laplace_continuation.jl` checks which conditional mode the marginal uses:
the one continuation from the prior reaches (BRM 0.2.147). One unit with a
squared-mean and a linear Normal observation has two conditional modes on part
of the population line. On both the whole-model and the sparse target:
- the value and the selected mode match a scalar oracle of the followed mode
  on both sides of the point where that mode ceases to exist, where the
  selection switches branch;
- an evaluation whose followed mode ceases to exist mid-way is counted in
  `folds`;
- finite differences match the gradient on each smooth piece;
- the two targets agree;
- the sparse target's `search` record names each component's stop and counts
  its refused full steps.

Plate models exercise the whole-model and sparse searches at a temporary
corner. They check a smooth unit alongside two that reach corners, a moving
second effect, and rejection at full weight when the corner persists.

Another model puts four one-compartment units far from their data, where equal
stages of the likelihood's weight land in one mode or another from one
population point to the next. Both targets' modes match a much finer path in a
closed-form copy of the density, along a line and at a point where a mode ceases
to exist, and the gradient matches finite differences.

A log-concave Poisson model takes one stage. Run it in the test environment
with `julia --project=test test/laplace_continuation.jl`.

`start_terms.jl` checks authored term initializers and deterministic prior bases
on StanBlocks and ReactiveKernels, with constrained read-back and coordinate
transport, effective bounds, known values, invalid addresses and overrides.
Run it directly in the test environment.

`gmrf_preconditioner.jl` checks a `gmrf` field's references against dense oracles,
without model lowering: each is one congruence with the determinant it reports,
in both channel combinations and through a star over coupled fields, and its blocks
between neighbouring times, or between a star's hub and another field, equal the
precision's. With a complete orthogonal probe set the rebuilt reference's exact
derivative cancels its estimate entry by entry, and with few probes the control
variate's derivative matches a central difference of its value.

`gmrf_laplace.jl` also compares a 640-state field and two coupled fields under
matrix-free algebra with exact algebra: value within four probe standard errors,
gradient against a central difference of the returned value.
`gmrf_vecchia.jl` checks the footprint representation's numerical core without a
backend: the exact Gaussian on a fully read grid with irregular gaps, the exact
time factor on synchronized reads at any neighbour count, separable channels, shared solves, gap
linkage, reverse derivatives against finite differences, the same footprint under
any row order on a tied lattice, and refusals. Outside the support (a zero or
infinite length, or lengths whose conditioning systems are numerically singular,
including the line-search proposal of snag `gmrf-neighbors-d-952fd2fb`) the density
and its derivative are `-Inf` with zero gradients, prediction's strict solve still
raises, and long lengths the system resolves stay finite.
`gmrf_vecchia_rk.jl` checks the term on RKBRMI: density and native reverse rule,
the `-Inf` answer of `rk_logdensity_problem` outside the support,
sampled channel factor, state plates under `locality = :error`, a strict
partition, replay from a fitted state, the same coordinates and density under
another row order, and refusals. `gmrf_rk_numerical.jl` checks the `mesh=` density
graph and its native Reverse gradient against a dense covariance, its sparse LDL,
and `-Inf` where the factor loses a pivot or a length is zero or infinite, with
long lengths it resolves exact against a 512-bit precision oracle; the other
`gmrf_rk_*` density files include it. `gmrf_vecchia_flatppl.jl` checks the padded
density a FlatPPL program of the term computes against the native one, with shared
and padded conditioning patterns, several channels, a state without parents and
lengths outside the support, and writes both programs of a model. With
`BRM_FLATPPL_PYTHON` naming a Python with `flatppl` and JAX it also compares the
written density and its derivatives there. `gmrf_vecchia_stan.jl` checks
valid Stan, the shared helper, RK/Stan parity through coordinate transport, replay
and descriptions.

Run the four FlatPPL files together with a Python environment containing
`flatppl` and CPU JAX to include the numerical checks. The Julia tests also
run without Python.

```sh
BRM_FLATPPL_PYTHON=/path/to/python julia --project=test test/run.jl \
    flatppl_forms flatppl_family_by flatppl_series gmrf_vecchia_flatppl
```

`flatppl_forms.jl` checks the exact GP with fixed and inferred scales, and
the daily masses of a lognormal delay (`censored_pmf`). It compares each
helper with the native function, including both tails and invalid scales,
and exercises both exports. Use flatppl-rust commit `c33f095c` or later
to load the delay program. Earlier compilers double the load time with
each nested function call ending in `erfc`.

`flatppl_series.jl` exports a pair of unequal-length hidden Markov series
and the five keyed member models shared with `rk_jax_models.jl`. With
Python it checks both formats at three points against the Julia score
and its five-point numerical derivatives. It also checks ten individual
lookups and their gradients, including matrices with one state or step.

`flatppl_family_by.jl` checks the mean and dispersion of a negative binomial
in a response that selects a family by row. Set `BRM_FLATPPL_PYTHON` to check
both programs' scores and gradients against Julia, including a Poisson row
whose unused negative binomial arguments are invalid.

`gmrf_laplace_start.jl` checks that the Laplace default start of a model-scope
`gmrf` field equals its `brm_start(rk, (;); base=:prior_median)` medians, for
declared laws, a known hyperparameter and a law reading a model-scope parameter.
It also checks that `brm_laplace_mode` and the `brm_laplace_plan` diagnostic use
that point, with the diagnostic at the unit point as a positive control.

`gmrf_small_length.jl` compares the normalized GMRF density, precision action
and diagonal against an independent 256-bit dense oracle on a five-vertex
mesh, through spatial lengths of `exp(-365)`. `gmrf_small_length_backends.jl`
checks the RK graph and Stan's Julia-compatible helper against that oracle,
including native Reverse gradients. `gmrf_small_length_runtime.jl` checks
the public RK and compiled Stan models' sampler values and gradients, and
distinguishes a finite tail density from a genuine `-Inf` overflow. The latter
two run directly with `julia --project=test test/<file>.jl`; the first needs
only Julia's standard libraries.

`start_values.jl` checks `brm_start`, initial values keyed by prior address,
on both backends. For a correlated population-PK model, a linked predictor,
a categorical predictor with a `Dirichlet` simplex, and an exact-total block,
it checks the addressed constrained values, the semantic transport's
agreement between the RK and Stan points, unaddressed coordinates kept at a
random base, and refusals of unknown addresses and invalid values. A model
with one lone `|ID|` per predictor checks that the default exact totals keep
each `|ID|`'s scale address, for `brm_start` and `brm_ranef_sd_coordinates`,
including the generated-quantities block of its prior program. It runs in
the test environment above.

`start_effects_scaling.jl` checks that `brm_start`'s explicit random-effect
solve on the Stan backend is linear in the model's size and in the given
levels: it counts the points constrained (`margins + 2` for an independent
block and `levels + margins + 1` for a level-correlated `gr(g; cor=...)`
block, whatever the number of given levels) and checks that adding margins
to a block costs less than one further constrained-plus-transformed vector,
on models whose transformed parameters dwarf the block. It runs in the test
environment above.

`nlme_estimation_ext.jl` covers the NLMEEstimation.jl protocol extension:
batched and single-subject evaluation (including `check_protocol` and online
SAEM on ragged joins and flat grouped rows), unit-partition population gradients,
analytic η Hessian blocks, Gaussian observation moments
and colored η Jacobians, `check_protocol`, and Newton posthoc against
independent oracles. Its Gaussian checks include arrays observed within plate
cells and a modeled scale shared by the observations in each cell. A periodic
`hsgp` read in a subject cell passes `check_protocol` with every preparation
checked at `type_stability = :error`, the sparse Laplace probe's data prefix
included. `runtime_numeric_settings.jl` checks that model's cell factors against
its whole likelihood in the test environment, so a landing that runs only that
environment still reaches them. The NLME extension test checks the batched
population gradient's Enzyme mode selection, preservation of explicit modes,
and agreement with an explicitly plain-mode derivative on a plate PK fixture.
A `ReactiveKernels.NumericalFailure` thrown by a model function leaves every
conditional protocol method as a `DomainError`, the signal on which an
estimator rejects a trial point, and the evaluations after it are unchanged.
NLMEEstimation.jl is not part of `test/Project.toml`. Run the file from a
copy of this environment that develops a local NLMEEstimation checkout:

```sh
cp test/Project.toml test/Manifest.toml <scratch-env>/
julia --project=<scratch-env> -e 'using Pkg; Pkg.develop(path="<NLMEEstimation checkout>")'
julia --project=<scratch-env> test/nlme_estimation_ext.jl
```

Without NLMEEstimation the file stops with an error rather than skipping.
Shared fixtures live in `nlme_fixtures.jl`. Its sparse-Laplace testsets check a
cell that reduces its data with `unique!(sort!(...))`, with both responses and
with one omitted: `check_protocol` and the Laplace value and gradient against the
same lengths computed by `sort!(unique(...))`. A stub product checks that a cell
group moves to reverse over forward on `EnzymeRuntimeActivityError` alone, whatever
Enzyme can take today.

`nlme_partition.jl` checks strict structural ownership before returning an
NLME model, including a cross-unit dependency in a dormant branch, and a valid
unit with no observations in one group. It also checks exact cell-wise
curvature edges and bounds allocations when observations repeat a support.
Its dense-point testset checks that a one-unit η gradient (RK's local-only
`shared=false` route) equals the η entries of the full gradient, that the
query and plan work points equal the unit point after every call, and that one
unit's allocations do not grow with the number of units (3 against 300). A
one-unit gradient allocates within 1 KB of RK's own call, so it does not copy
the model to the heap.
`nlme_units_panel.jl` covers nested
partition likelihoods, gradients, cell-based Hessian sparsity and allocation
scaling. In `nlme_svi.jl` the longest part is the panel with a grouped HSGP
(filter `space-time panel`, or one of its four variants, such as
`space-time panel: per level`); its set of roles prepares no gradient. The filters
`minibatch split` and `structural footprints and target split`, which check the
wider SVI gradients, took 320 s (with the process's warm-up) and 423 s, and the
three comparisons with NUTS 44, 51 and 36 s. Run the panel for a change to
grouped HSGP terms, and name the other sets for a quick check.

`nlme_car_separator.jl` checks the separated CAR law, coordinate transport,
replays and sparse unit supports. Its `car identity geometry` filter checks
strict cell values and structural ownership independently of unit plans.
The `strict car partitions` filter compares
both shared and unit gradients with independent per-cell reverse passes for
ICAR and BYM2, including CAR unit terms. Graph-visible identity geometry needs
ReactiveKernels 0.1.33 / ReactiveKernelsPPL 0.1.27 or later; strict partition
evaluation requires 0.1.36 / 0.1.30 for uniform empty/nonempty plans and
scheduled-loop resets. Lower-bounded shares completions evaluated
through strict partitions (`nlme_lower_shares.jl`) require 0.1.42 / 0.1.39,
which keeps shapes through nested data-only helpers inside sampled
expressions. Scan-captured sigma rows and censored ragged factors need the
0.1.47 / 0.1.43 floors. Shared-prefix value queries and gradients need
0.1.48 / 0.1.51; packed gathered-column shapes need 0.1.50 / 0.1.52.
RKPPL 0.1.54 or later also keeps shared-prefix binding in the
latest world and preserves custom packed-vector storage and local reads.
The grouped HSGP variants in `nlme_svi.jl` check
value/gradient parity and shared-cache refresh across changed points.
Both partition fixtures use ordinary Enzyme Reverse
with the repaired dogfood revision pinned by `setup_env.jl`.

`nlme_laplace_capability.jl` checks an optional Laplace refusal using a helper
without a row form inside each subject's cell. It verifies that the capability
probe returns `false` and caches the RK locality diagnostic, ordinary protocol
checks and a short SAEM fit succeed, explicit integration rethrows the same
diagnostic, and unrelated errors propagate. A toy recurrence whose selected
outputs are summed is integrated: its Laplace values and population gradients
equal the exact Normal marginal's. A supported nested model remains
Laplace-capable. Run it in the same NLMEEstimation scratch environment.

`nlme_integrated.jl` covers NLMEEstimation's integrated families on BRM
models: SAEM integrates the chosen covariance families by BRM's sparse Laplace
and samples the rest. `check_protocol` with each set of families integrated
on a Normal and a Poisson nested model compares the values, modes and
covariance blocks with NLMEEstimation's own Laplace and the gradients with
central differences. The fully integrated corner test compares a reordered
subset's values and gradient with the same model built without the subject
whose mode stays on a corner. Laplace-EM on a Gaussian nested panel reaches
the direct L-BFGS maximum of the same objective, and SAEM sampling the
subjects with the units integrated ends within half a log-likelihood unit of it.
`brm_ladder_fit`'s rung 3 runs two SAEM phases with replanning between them on
that model written as formula rows, whose affine Normal reads the automatic plan
certifies, so both families are integrated and SAEM is Laplace-EM. Written with
a `@plate` cell (`nested_model`), the automatic plan samples both families (it
does not certify a cell's log-concavity), so rung 3 is ordinary SAEM and needs
`burnin < iterations`; naming the groupings in `integrate` opts them in. Run it
in the same scratch environment. NLMEEstimation 0.2.4 needs WarmupHMC 0.2.8 and a
Treebars with `ProgressInterrupted`, so develop those checkouts in the same
`Pkg.develop` call as NLMEEstimation.

## Description PDF rendering

`description_tex.jl` checks Student-t sampling equations for standard, affine,
long-expression and embedded kernel models while preserving their source,
data, priors and model identity. It also runs under the root project. Add
`--pdf` to compile the complete public Markdown through Quarto and LuaLaTeX:

```sh
julia --project=. test/description_tex.jl --pdf
```

This explicit PDF mode requires Quarto and a working LuaLaTeX installation;
render failures propagate. Outputs use a temporary directory, or the directory
specified by `BRM_DESCRIPTION_TEX_OUTPUT`.

## Standard parametrization by default

`standard_default.jl` checks that `SBBRMI`, `generative_plan` and
`brm_descriptor` emit the standard (non-centered) parametrization when no
`total_groups` is given, and that an explicit `total_groups=:auto` builds exact
totals without a warning. The totals files below pass `total_groups=:auto`
explicitly:

```sh
julia --project=test test/standard_default.jl
```

## Mean-located exact totals under adaptive centering

`total_effects_mean_location.jl` checks that `adaptive_centering_problem`
centres each total on its column's least-squares fit on the column's location
design (the mean of the totals for a plain block; group-level predictors widen
the design), on a plain block and on one with group-level predictors: the
column table, the exact map (round trip, log-Jacobian against finite
differences and its closed form `sum(log a) + logdet(W'W) - logdet(W'AW)`,
aliasing, wrapped density and gradient), the `c = 1` and `c = 0` frames, the
window rule's per-cell candidates against a direct rebuild of each cell's
frame, `select_total_centeredness` against those candidates, the controls
round trip and report, an online fit, and totals beside an ordinary correlated
block (declared and learned order), whose controls keep the joint pair order:

```sh
julia --project=test test/total_effects_mean_location.jl
```

## Per-predictor S2Z weights

`s2z_per_predictor_rho.jl` checks `s2z_rho = [:mu => w_mu, :sigma => w_sigma]`
on two predictors with different coefficient counts on one S2Z grouping: each
block gets its own weights; the Stan source equals the scalar build's, with only
the `s2z_rho_*` data changed; the compiled model runs; unknown, missing,
duplicate and non-Symbol predictor names and a wrong per-predictor length are
refused; and a single `predictor => w` pair works:

```sh
julia --project=test test/s2z_per_predictor_rho.jl
```

## Exact totals and sum-to-zero priors that read data

`integrated_prior_data_fields.jl` builds each exact-total and sum-to-zero model
twice, its population priors as numbers and as data fields, and checks one source
across the values and equal blocks, coordinates, log density, gradient and
generated quantities against the literal twin, the refusals of what cannot be
integrated, and replay, rebuild and transport of the fitted prior:

```sh
julia --project=test test/integrated_prior_data_fields.jl
```

## Exact totals beside offsets

`total_effects_offset.jl` checks that `offset(...)` terms, of data and of a
model value, leave an otherwise eligible block on exact totals under `:auto`.
Its BridgeStan density equals the conventional program's marginal over the
integrated intercept at random points. It also checks that `reprocess` rebinds
the offset column, that `population_model` keeps the offset, and that the
description stays complete. An explicit `total_groups=[:g]` must raise an error
naming every predictor whose block on `g` would stay conventional:

```sh
julia --project=test test/total_effects_offset.jl
```

## Exact totals for some blocks of a group

`total_effects_selection.jl` checks `total_groups=[:g => [:b]]` on several
per-unit linear predictors that share one grouping and one `@plate` cell:

- `:auto` stays conventional;
- a whole-group request names each skipped predictor, why, and the eligible
  subset;
- the pair form integrates exactly the named blocks;
- the malformed or ineligible requests are refused.

Its BridgeStan density equals the conventional program's marginal over the
integrated intercept, also for a block whose scale prior is
`truncated(Normal(0, 1); lower=0)`. It checks that `generative_plan(plan,
new_df)` keeps the fitted selection, and that the joint WarmupHMC wrapper maps
the totals beside the group's conventional blocks:

```sh
julia --project=test test/total_effects_selection.jl
```

## Zero-bounded scale priors on S2Z and exact totals

`s2z_scale_prior_bounds.jl` checks that an S2Z block's `sd(...)` prior
written `restricted(F; lower = 0)` or `restricted(F, 0, Inf)` emits the same
Stan program as plain `F`, for an `(1 | g)` block addressed `sd(lp, g)` and for
one-margin `|ID|` buckets. A `truncated(F; lower = 0)` scale gives a BridgeStan
density that differs from plain `F`'s by one constant. Other bounds and
families stay refused, and the error lists the supported laws. The shared
scale-prior rule is checked directly, and on an exact-total block:

```sh
julia --project=test test/s2z_scale_prior_bounds.jl
```

## Exact-total descriptions

`description_totals.jl` describes each synthetic model under the default
automatic exact totals and under `total_groups=()`. Shared logical prior
identities must carry identical families, arguments and support in both
programs, and the totals description must be complete. It also covers remaining
population columns, independent total columns, Student-t and flat population
priors, a kernel cell, coordinatewise generated vector priors with a consumer
family gap, and the retained sum-to-zero gap. It runs under the root project:

```sh
julia --startup-file=no --project=. test/description_totals.jl
```

## Group-level predictors in exact totals

`total_effects.jl` checks the exact-total Stan density, its gradient and
recovery against a Julia reference, with and without per-group design values
`W`. The reference subtracts beta's exact conditional density at two different
betas, which agree only for the true conditional moments.
`total_effects_group_predictors.jl` checks that a population column constant
within the block's groups, or equal to a random slope times a per-group value,
is integrated with the matched coefficients. Each totals program's log density
equals the conventional (`total_groups=()`) program's with those coefficients
integrated out. It also covers generated deviations, recovery,
`brm_population_effect_coordinates`, `population_draws`, `brm_start`,
centering locations, `population_model`, descriptions, frozen replay and rebuild
refusals for changed group-level values, transport for a new group, and the
legacy rebuild of a fit recorded without per-group values. Columns that vary
within a group, or that would make the totals' mean design rank-deficient,
stay sampled. `string_categorical_coordinates.jl` checks that a group-constant
`String` column stays sampled, like a `CategoricalVector` column.

```sh
julia --project=test test/total_effects.jl
julia --project=test test/total_effects_group_predictors.jl
```

## In-cell distribution combinators

`description_cell_combinators.jl` describes `@plate for` cells whose
observations use StanBlocks' `censored`, `truncated`, `weighted` and
`interval_censored` combinators. A call-form family is an argument child; a
token-form family is a `:family` child over the token's arguments, which a
family hook sees by its actual callable. Bounds are read from the keywords or,
after a call-form family, from the positional arguments, as in
`censored.(Normal.(m, s), lo, nothing)`. A token's arguments never render as
bounds, and a call whose bounds are not read stays a coverage gap. The in-cell
censoring prose matches the formula wrapper's. A combinator token in `weighted`'s family position takes
`weighted`'s bounds, so `weighted(censored, w, normal, m, s; lower=lo)`
describes the same censoring as the call form
`weighted(censored(Normal(m, s); lower=lo), w)`. It runs under the test project:

```sh
julia --startup-file=no --project=test test/description_cell_combinators.jl
```

`description_concatenation.jl` describes `vcat` in its two roles. As a value in
a `@plate for` cell, such as the dose-axis gather's `vcat(0.0, log_F[doses[i]])`,
it is a covered built-in rendered as a stacked vector. As the distribution of
`~`, here in an included `@slic` submodel, it stays the block-wise prior family.
It runs under the test project:

```sh
julia --startup-file=no --project=test test/description_concatenation.jl
```

`description_known_values.jl` describes random-effect blocks held at known
values. A correlation held at the identity (`cor(:, ID) = I`) leaves the
margins independent, with covariance D²; a known matrix is described as such.
A known `sd(...) = v` or `cor(:, ID) = R` is the point mass `Dirac`, a
described law with a matrix shown as a matrix, and the sampled scales of such
a block are listed once, as its `sd` priors. It also checks the mean and
dispersion of `NegativeBinomial2`, at top level and in a `@plate` cell. It runs
under the test project:

```sh
julia --startup-file=no --project=test test/description_known_values.jl
```

`description_beta_binomial.jl` checks `BetaBinomial2` scientific descriptions
in English and German: formula responses, scalar and predictor-driven
plate-cell observations, argument order and count moments. It also checks
that describing a prepared model preserves its code,
data, identity and effective prior IDs. Run
`julia --startup-file=no --project=test test/description_beta_binomial.jl`.

`description_cell_functions.jl` describes the elementary functions a `@plate`
cell's statements use: `log1p` and `expm1` by their standard names,
StanBlocks' `reshape(v, m, n)` as the column-major fill, and StatsFuns'
`normcdf`/`norminvcdf` as Phi and its inverse. It runs under the test project:

```sh
julia --startup-file=no --project=test test/description_cell_functions.jl
```

`description_dotted_calls.jl` describes a dotted model-scope call by the
function it applies: StanBlocks' `inv_logit`, a qualified name, an alias, and a
model's own function through its hook. It also checks that a dotted function of
a whole array, `sum.(v)`, stays a coverage gap and is written with its dot.
The matrix power `M ^ 2`, the matrix exponential `exp(M)` and a product of three
matrices are described, in English and German, apart from their dotted calls.

```sh
julia --startup-file=no --project=test test/description_dotted_calls.jl
```

`description_products.jl` checks the signs of products: `M .* B` of two arrays
is written with ⊙, and a matrix product or a product with a number with a dot,
at model scope, in a `@plate` cell and in a sum over its rows. It runs under the
test project:

```sh
julia --startup-file=no --project=test test/description_products.jl
```

`description_link_callables.jl` describes the `logit` and `logistic` links as
the fitted model evaluates them, in English and German: a formula's
`logit(p) ~ 1 + x`, and a cell's `logistic(eta[i])`, `logistic.(u[i])` and
`logit(w[i])`, bare or qualified through LogExpFunctions, and StanBlocks' own
`logit` in an included SLIC model. A cell's value-position `logistic` is the sigmoid the Stan program
evaluates as `inv_logit`. On the right of `~`, `logistic(location, scale)` stays
Stan's logistic distribution and remains a reported gap. It runs under the test
project:

```sh
julia --startup-file=no --project=test test/description_link_callables.jl
```

`description_comparisons.jl` describes comparisons: model-scope numeric
indicators `1.0 * (vessel .== 2)` with each of `.==`, `.!=`, `.<`, `.<=`, `.>` and
`.>=` written as the indicator `\mathbf 1\{…\}`, in both languages, and `|`
and `&` of comparisons in a `@plate` cell as one indicator of their logical
or/and, a nested connective parenthesized. A formula's `(1 | g)` keeps its
group term. It runs under the test project:

```sh
julia --startup-file=no --project=test test/description_comparisons.jl
```

`description_record_members.jl` checks shared and distinct observation equations,
keyed prior links, record-field documentation, callable hooks and replay for
repeated record components, including members that read a parent parameter
and a shared group effect. Run it with
`julia --startup-file=no --project=test test/description_record_members.jl`.

`description_plate_cells.jl` checks that a `@plate for` cell is described as
written, in its own index. It covers:

- entry reads `x[i]`, row reads `x[rows[i]]` with each row set stated once,
  and `indexin` positions;
- a `groups(g; order = t)` plate's group rows;
- a sum over one row set, also when a long relation names it as one term;
- a collected output `y[i] = …`;
- a cell latent among the cell's statements and in the prior table.

It also checks that no input binding gets a symbol, that each part's sentences
come before its own equations on the page, and the incomplete-page line in both
of its variants and in both languages. It runs under the test project:

```sh
julia --startup-file=no --project=test test/description_plate_cells.jl
```

## ODE solvers in kernel cells

`rk_kernel_ode_cell.jl` runs the population-PK `@plate for` cell of
`nlme_fixtures.jl` with its closed-form concentration replaced by Stan's
`ode_rk45`, `ode_rk45_tol`, `ode_bdf` and `ode_bdf_tol`, spelled as
stanblocks-use §29 writes them (`rep_vector`, `to_array_1d`, `[:, 1]`,
`to_vector`) with a `@deffun @juliacompat` right-hand side. On RKBRMI each
solve is checked against the closed-form model's density and Reverse gradient
at the same coordinates, and the tolerance-controlled forms against the
compiled Stan density and gradient. The "Julia ODE calls" testset also checks
the exported solvers directly and uses a two-state transfer model to test
matrix orientation and gradients through both the initial state and the
rates. It compares both backends with the closed form at default and tight
tolerances. The file needs ReactiveKernels with
`rk_ode_rk45_tol` (`ce48fc77` or later, which the test environment's pin
contains) and the solver packages, which the test environment does not carry,
so under `--project=test` it fails at its `using` line by design. Run it from a
copy of this environment that adds the solvers:

```sh
cp test/Project.toml test/Manifest.toml test/LocalPreferences.toml <scratch-env>/
julia --project=<scratch-env> -e 'using Pkg
    Pkg.add(["OrdinaryDiffEqLowOrderRK", "OrdinaryDiffEqBDF", "SciMLBase", "SciMLSensitivity"])'
julia --startup-file=no --project=<scratch-env> test/rk_kernel_ode_cell.jl
```

On BRM 0.2.64 with ReactiveKernels `3deb61ae` that passes 171/171 (a Linux fleet host,
2026-10-29); adding the solvers precompiles 56 packages in about 9 minutes.

`kernel_ode_cell.jl` remains
the Stan-only gate for the closure-style `kernel(...) do` spelling.

`rk_ode_solve_failure.jl` needs the same environment, without
`OrdinaryDiffEqBDF`. Its cell integrates dy/dt = k y², which blows up at
t = 1 / k. At a point past that time, `rk_logdensity_problem` answers `-Inf`
and a `NaN` gradient, and the next good point evaluates bit-identically.
BridgeStan rejects the same point. A `DomainError` raised in the cell still
propagates.

## Native GP and dual HSGP adoption

`rk_gp_covariance.jl` checks BRM-owned squared-exponential and periodic
covariance construction, multivariate locations, duplicate-location jitter,
input ownership, graph composition, independent density and native Reverse
coordinates. `rk_dual_hsgp.jl` checks the exact public motorcycle dual HSGP
against independent normalized densities and all 44 gradients at three points
and four centeredness settings; it reuses the existing hashed public data.
Both load the real ReactiveKernels extension.

`rk_gp_multiaxis.jl` checks exact formula GPs with multiple isotropic axes
and one or more anisotropic axes. It compares covariance, normalized density
and every native Enzyme gradient coordinate with an independent oracle and
generated Stan. It also checks printed-source replay, duplicate-location
jitter, known per-axis scales, and two readers sharing a named latent draw.

`rk_rejected_factorization.jl` checks a trial point at which a computed matrix
has no Cholesky factor: an exact `gp(x)` covariance, the coherence of
`multigroup(Omega, tau)` and the inducing-point kernels of
`multigroup((x, y), lambda; method=:inducing)`. The density is `-Inf`, the gradient
`NaN`, and the next point has the values it had before. A `gp(x)` of known scales
that has no factor still raises. A fitted state saved before the program named the
failure still opens, and its identity is unchanged.
`rk_multigroup_hsgp_graph.jl` checks the same point in the JAX module and
`rk_cpp_cells.jl` the status of the compiled C++ sampler. The file also checks a
`BetaBinomial`, a `Gumbel` and a `family_by` response whose scale or shape underflows
to zero, which ReactiveKernelsPPL rejects in the same way.

**The JAX parts of `rk_multigroup_hsgp_graph.jl`, `family_by_exports.jl` and
`nlme_svi_authored_factors.jl` need a Python with our JAX fork.** Their modules
report a missing factor or a scale of zero, which no JAX release supports. With a
released JAX (`pip install "jax[cpu]"`) they refuse to import, so the test fails and
is not skipped. For `family_by_exports.jl`, install the fork listed by
[`jax_requirements(source)`](../docs/src/jax.md#python-packages).
With `cd740566d` the truncated
Normal/Gamma module imports but fails at `log_density` on the batched Gamma series.
A module exported with `runtime_checks = :debug_check` runs on a
released JAX. `rk_multigroup_hsgp_graph.jl` checks that this export requests
no fork and has the native density.

These focused scripts use RK's public `recipe_inventory` and
`rk_cholesky_lower` APIs. Run them
in an environment carrying RK `db4f16aa0f3d768e376269429ec613691c743b13`
or a descendant containing both APIs and the precompiled graph allocation
repair and native prepared-callback Reverse repair. The matching nested
packages share the same checkout. The
`test/Project.toml` source revision carries that floor:

```sh
julia --project=test test/setup_env.jl
julia --project=test test/rk_dual_hsgp.jl
julia --project=test test/rk_gp_covariance.jl
julia --project=test test/rk_gp_multiaxis.jl
```

## Python/JAX modules

`rk_jax.jl` translates RKBRMI fits and replays with
`jax_source(rk.model, rk_bound_plan(rk))` and checks that BRM's preprocessing
(level codes, fitted `zscale`/`center` anchors, cell flattens) is the module's
`prepare_data`. With `RK_JAX_PYTHON` naming a Python that has `jax`, it also
compares each module's `log_density` and `jax.grad` with the native density
and its central differences, through the pinned ReactiveKernels checkout's
`test/jax_python.jl`; without it those comparisons are skipped. It needs an RK
with `jax_source` and `prepare_data` (`888bdfd42` or later). Its grouped-read
case (`groups(group => cells)` read in a cell, ordered or not) checks that the
row partition is `prepare_data` host code and that the densities match: that
needs RK 0.1.138 (`51e6404f`), whose host code writes a list element in place
and translates only a decided arm, and whose reductions over a gather through
a ragged row mask the padding. The standard pin carries both:

```sh
python -m venv <jaxenv> && <jaxenv>/bin/pip install "jax[cpu]"
RK_JAX_PYTHON=<jaxenv>/bin/python julia --project=test test/rk_jax.jl
```

A module that can report a numerical failure at a trial point needs our JAX fork.
See `rk_multigroup_hsgp_graph.jl` above.

`rk_jax_models.jl` is the model-level parity suite, and `rk_jax_delays.jl` is its
part for delay distributions, which takes over half of the suite's compute. Run
that part when `src/censored_delays.jl`, or ReactiveKernels' JAX lowering or
version, changes. Both take parts of testset names as arguments, and both compare
through `rk_jax_parity.jl`: `jax_module_driver.jl` runs each module once in Python
over several datasets and points, and its results are compared with the native
RKPPL queries of the same binding. At every point these are `log_density`,
`log_prior`, `log_likelihood` and `log_jacobian` under `jax.jit` with the prepared
data closed over, `log_density` with them traced as arguments, `jax.grad` in both
forms against the native Enzyme gradient, and `constrain` and `values=` outputs. The
functions run without `jax.jit` at the first point, and for the delays also at the
points far in a tail. One module takes the prepared data as arguments in all four
functions; it also evaluates a second dataset with other sizes and other prior
values given as data, whose RKPPL program is identical. A test of another file names
the forms it reads (`brm_jax_run(...; forms, eager_points)`); the driver does not
compile the rest. The BYM2 checks include graphs with islands, where the mixing
weight must have a finite gradient. They also check that the module takes
row labels and fitted node labels for a graph with repeated observations and
an unobserved node. A two-area example reads an indexed BYM2 field in a
logit predictor. Another combines BYM2 with an HSGP projected over
integer and string grouping labels. `BRM_JAX_REQUIRE=1` turns a missing
`RK_JAX_PYTHON` into a failure instead of a skip. `BRM_JAX_WORKDIR=<dir>`
keeps each run's module, inputs and Python stderr.

```sh
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/rk_jax_models.jl
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/rk_jax_delays.jl "daily masses"
```

`julia --project=test test/family_by_bounded_laws.jl` checks per-law bounds
in responses and plate cells. It compares compiled Stan and native RK
densities and gradients with Distributions and central differences, including
open endpoints, nested truncation and dotted cell laws. The count tests also
check both parameters of a bounded `NegativeBinomial2` on RK.

`family_by_exports.jl` checks data-selected scalar and vector priors and
weighted Poisson/negative-binomial responses against independent densities.
It runs JAX values and gradients, compiles and executes the C++ value entry,
and emits its gradient entry. **The compiled C++ gradient is checked only with
`RK_CPP_ENZYME_PLUGIN` set.** Without it the checks are marked as skipped.
Use `LLVMEnzyme-21-9e85705d.so` with `clang++-21` and `opt-21`. The plugin from
`f9225657` stops with "Mismatched activity" in two sets. The variables
`RK_CPP_ENZYME_CLANG` and `RK_CPP_ENZYME_OPT` select other matching tools.
The truncated responses include a tight upper bound (`hi = 0.5`) where the
compiled gradient used to have the wrong sign. The test uses
`boost_jll` for the loggamma and digamma headers by default. Set
`RK_CPP_BOOST_INCLUDE` to use another Boost include directory.
Each export is reused with changed codes, bounds and lengths, including empty
vectors. It uses the same JAX environment
variables, with a Python that has our JAX fork (see `rk_multigroup_hsgp_graph.jl`
above), and requires a `c++` compiler.

A prepared value is a JAX pytree, not always one array: ReactiveKernels passes
an array of tuples or records as the tuple of its columns, which can differ in
shape or be `None`. The driver records each leaf's shape in the value's own
structure (`[3]` for one array, `[[3], [3, 2], nothing]` for such a tuple) and
then evaluates the functions. `jax_module_driver_pytree.jl` checks this on a
hand-written module (two padded vector fields, a number field, their lengths
with `None`) against an independent Julia density and gradient. It needs only
JSON and `RK_JAX_PYTHON`, not ReactiveKernels.

```sh
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/jax_module_driver_pytree.jl
```

The file requires ReactiveKernels' JAX lowering as it landed on RK main
(RK 0.1.132 / RKPPL 0.1.140 or later; the test pin is `1c40ad337`) and refuses
to run below it. The CDF-based laws, jit with the prepared data traced as
arguments, size-generic modules, per-group AR(1) scans, nested `constrain` and
the multi-axis and level-correlated HSGP terms are required checks. Its testset "every definition BRM emits is documented"
also checks, natively, that every definition RKBRMI emits carries a docstring
and that `rkppl_documentation` keeps each submodel's.

`rk_jax_inference.jl` takes one representative model (a synthetic station
network: ragged per-station series, a covariate with gaps through `mi()`, a
seasonal `hsgp`, correlated station levels and sensitivities, log-normal
readings). It checks parity first, then samples the posterior natively
(WarmupHMC's quorum sampler) and in Python (NumPyro's NUTS on the module's
`log_density`, which needs `numpyro` in the same Python). It compares every
scalar constrained quantity: the two means must agree within 4.5 combined
Monte Carlo standard errors. It also compares predictions at posterior draws.
About 10 minutes on one CPU; `BRM_JAX_RUN_DIR=<dir>` writes the fixture,
versions and results as a run directory (`manifest.json`, `parity.json`,
`fit.json`, `predictive.json`).

```sh
<jaxenv>/bin/pip install numpyro
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/rk_jax_inference.jl
```

`rk_jax_reproduce_driver.jl` checks that `research/jax/reproduce.jl` parses whole
on Julia 1.10, selects and hashes both driver scripts (`reproduce.jl` and
`sample_numpyro.py`) in an isolated temporary directory without touching committed
results, and exercises the shared `flat_names`/`constrained_scalars` reader
(`test/rk_constrained_scalars.jl`) used by `reproduce.jl`, `rk_jax_inference.jl`
and `rk_jax_parity.jl`. No sampling or Python is required.

`docs_ou_backends.jl` and `docs_wastewater_backends.jl` run two published
documentation models through their retained artifacts, with their data and
priors unchanged and no fit: the irregularly observed Ornstein–Uhlenbeck
process of `research/ema_ctsem/docs_model.jl`, and the public wastewater model
of `research/wastewater/cdc_ww_inference.jl` with `data.jl`. Their numerical
helpers are `StanBlocks.@deffun @juliacompat` blocks, so one definition is both
the Stan function and an ordinary Julia method. Each file also loads a copy of
the source without `@juliacompat`. It checks that the emitted Stan is
byte-identical to that copy's and that `stanc` accepts it.

- OU, at 6 and 40 observations: the helper equals an independent
  exact-transition oracle. At three points, the native density equals the
  oracle's density (priors, likelihood and Jacobian), and its Enzyme Reverse
  gradient equals the oracle's central differences. The JAX module matches
  the native value, gradient and constrained `state` in every form:
  `log_density` eager, under `jit`, and under `jit` with the data traced as
  arguments, plus `jax.grad` in both forms.
- Wastewater: each helper's Julia semantics, on small hand-computed cases
  and on Julia's per-cell column collections. It also checks both one-sided
  slopes at the shedding curve's `viral_peak = 0` kink, where the derivative
  does not exist, so the test points avoid it. At three points the native
  density is finite, and its Enzyme Reverse gradient agrees with central
  differences along two random directions. The JAX module matches the native
  value and gradient in every form.

Both were verified together on ReactiveKernels 0.1.180 (`76708e00`,
ReactiveKernelsPPL 0.1.160), StanBlocks 0.2.42 (`d8257e16`), Enzyme 0.13.220
(`b86741c8`, libEnzyme `4990aa11`), Julia 1.10.12 and JAX 0.12.0.1. The JAX
modules need that ReactiveKernels: the wastewater module still failed on 0.1.179.
The test environment includes the required RK emitter and StanBlocks fixes.
The wastewater's native gradient was verified on that Enzyme line, because registered Enzyme
0.13.219 lacks its `make_zero(Core.Binding)` repair.

```sh
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/docs_ou_backends.jl
RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/docs_wastewater_backends.jl
```

`docs_model_pages.jl` evaluates the docs pages built from these two files
(`docs/src/state-space.md` and `docs/src/wastewater.md`) and
`docs/src/filtering.md`, built from `research/filtering/model.jl`. It runs, in page
order and as Documenter does, every `@eval` block that reads the page's research
source. Those pages find the declaration and the helper prelude by text markers
such as `StanBlocks.@deffun @juliacompat begin`, so a changed marker fails here
and not only in the Docs workflow. It also checks the Stan pane with `stanc`.
On ReactiveKernels 0.1.180 or later it checks that the JAX pane holds the
emitted module rather than the emission error.

The same file checks both comparisons in `docs/src/adaptive-centering.md`
(Eight Schools and HSGP). It finds Stan by language, runs `stanc`, and checks
that the displayed SLIC body calls the configured submodels shown above it.
For the grouping projection in `docs/src/terms-reference.md`, the JAX pane
must show the emitted module or the exporter's own `JAXEmissionError`. For the
grouped HSGP length scale with a site slope on the same page, it must show the
module, with `prepare_data` and `log_density`. That needs ReactiveKernels 0.2.12
or later.

`new_groups_docs_page.jl` runs the model syntax page through the documentation
validators, checks the generated Stan model with `stanc` and runs the compiled
reader example on that same model for one and five new groups.

The page tests load `Main.BRMDocsComparisons` once, as Documenter does.
Run them together with

```sh
julia --project=test test/run.jl docs_model_pages new_groups_docs_page renewal_docs_page space_time_fields_docs_page variational_inference_docs_page
```

`api_docstrings.jl` parses every `@docs` block in `docs/src/api.md` and verifies
that each listed binding has a docstring registered in `BayesianRegressionModels`
or its `StanBlocks` extension (guarding against detached docstrings such as
putting a `const` or helper between a docstring and its function before
`Docs.yml` runs). Run it with `julia --project=test test/api_docstrings.jl`.

## What a check costs

Most of a model test's time is compilation, so a check is cheap when it compiles only
what it reads:

- `rk_density.jl`: `rk_density(rk, u)` prepares the density without a gradient. Preparing
  a gradient compiles and runs it once. `rk_density_and_gradient` is for a check that
  reads both, and `consumer_problem(brmi; ad_backend=nothing)` (`rk_consumer_support.jl`)
  for a compiled problem.
- `build_stan(sb, name)` (`rk_consumer_support.jl`) builds an SBBRMI. Programs with the
  same text share one library, whatever their test calls them.
- `brm_jax_run(...; forms)` compiles the named forms of a Python/JAX module, and
  `brm_jax_charted_run` a module with centering cells. Points and charts of equal shapes
  share a compilation.
- When cases reach the same code, one model that holds them all costs one compilation.
  Name the case in its variables, so that a failure still says which one it is.
- A case that needs its own model gets its own `@stestset`, with the case in its name,
  and builds the model inside. A run can then choose it.
- A file's header names the files that a change of its subject needs beside it.

## Chunking heavy suites

`rk_artifact.jl` checks export from both the original model and its fit,
including callable names that change on each emission and a joint population
block split by predictor activity. `rk_retained_transport.jl` saves and
reopens the fit of a shared subject block with one response absent, checks
its coordinates against Stan, and also covers both responses observed.
It attaches `RKBRMI(brmi, artifact.plan, built)` to
the artifact route's existing build. It checks normalized compiled Stan
densities, every ordinary Reverse coordinate and the physical-check return
schema. A replay without one response also checks coordinate transport against
the Stan cross-validation program. A centered SBBRMI maps
exactly onto the same build (densities and gradients included) while the
permutation-only helpers refuse it; invalid input and a corrupted permutation
remain errors. Public block metadata identifies known parameterization mismatches
before compiling Stan. `rk_coordinate_transport.jl` covers the broader semantic inventory,
including HSGP terms, ungrouped and grouped, which are paired by term and
parameter, and the typed refusal of a Horseshoe inside a component call.
Run either file with `julia --project=test test/<file>.jl`.

Files with many testsets spell their blocks `@stestset` (defined in
`testset_filter.jl`, covered by `testset_filter_check.jl`) instead of
`@testset`, so a run can choose some of them: pass substring filters matching
testset names as trailing args, or comma-separated via `BRM_TEST_FILTER`
(union). An empty filter runs everything; a non-empty filter that matches
nothing exits 1 rather than reporting a hollow green. Choose all the sets you
need in one process: each new process compiles its first model again, which takes
250 to 400 s for `rk_coordinate_transport.jl`. Split a file over processes only
when memory is short (`rk_parity.jl`, `rk_emitter.jl`). Filter by a distinctive
part of a name; a prefix many sets share, such as "coordinate transport",
chooses nearly all of them.

```sh
julia --project=test test/rk_emitter.jl "group-C" "fail closed: group-C"
BRM_TEST_FILTER="von-Mises,mixture" julia --project=test test/rk_parity.jl
```

A new heavy file adopts the same contract with one `include` plus the macro:
`include(joinpath(@__DIR__, "testset_filter.jl"))` after `using Test`, then
`@stestset "name" begin ... end` per block a run may choose.

`hsgp_hyper_prior_support.jl` checks explicit priors on authored log HSGP
intercepts through both RK and Stan. The reported grouped model and an
ungrouped control retain unbounded Normal intercepts; bounded and normalized
truncated priors keep their own support and density constants. The checks
compare independent normalized densities, every ordinary Reverse coordinate,
compiled same-BRMI Stan, group-specific floors and full printed-source replay.

`missing_covariates.jl` checks joint continuous `mi(x)` predictors through
StanBlocks. It compiles Normal and LogNormal models and compares normalized
densities and all unconstrained gradients with an independent explicit
observed/missing split, then resolves completed covariates and derived values
through public logical output coordinates. Separate blocks cover complete
conditional observations, observed-only transform anchors and their degenerate
cases, frozen row masks, and retention
of fitted missing coordinates during subject kernel CV. It uses only root
dependencies, so `julia --project=. test/missing_covariates.jl` also works;
trailing filters such as `anchors` or `kernel CV` select focused blocks.

`mi_intercept_only.jl` checks an intercept-only predictor that only an `mi(...)`
likelihood sizes: `log(sigma) ~ 1` or `mu ~ 1` read by `mi(y) ~ Normal(...)` or
`LogNormal(...)`, and the scale of a covariate model `mi(x) ~ LogNormal(mx, sx)`.
SBBRMI sizes it by the column's row count `n_rows_y` and RKBRMI fills it over
the column's rows; replay recomputes both. Densities and gradients on both
backends equal a twin
that declares the intercept as a scalar parameter. Run
`julia --project=test test/mi_intercept_only.jl`.

`rk_single_level_factor.jl` checks a single-level treatment-coded factor on the
RK route. Its K=1 source equals the K=2 source apart from the level list and the
zero-width coefficient declaration, as SBBRMI declares `vector[0]`. Densities and
every native Reverse coordinate equal the factor-free model, including R2D2 and
Horseshoe predictors, and same-BRMI compiled Stan agrees through the coordinate
transport. Run `julia --project=test test/rk_single_level_factor.jl`.

`rk_missing_value_predictors.jl` checks native completed covariates with fixed
observed-only standardization anchors, shared correlated subject effects and
subject-kernel composition. It compares full normalized densities and all
inference gradients with independent and compiled same-BRMI Stan controls,
and replays complete printed definitions/data. Observed-only declarations and
complete real columns retain their modeled observations without missing
inference coordinates. Run `julia --project=test
test/rk_missing_value_predictors.jl`; trailing filters select individual
blocks. These are public producer controls, not original application or
performance acceptance.

`rk_completed_vector_terms.jl` checks formula predictors built from cumulative
sums and joined slices of completed covariates. It checks fitted constants
against the observed outputs of the full calculation, including reordered
and repeated indices, and compares densities and gradients with independent
Julia calculations. Run `julia --project=test test/rk_completed_vector_terms.jl`.

`rk_completed_covariate_axes.jl` checks a completed subject covariate feeding
ragged kernel cells with their own likelihood, scalar covariate hyperpriors,
and two correlated subject predictors. It compares normalized densities and
all native Reverse gradients with an independent oracle and compiled
same-BRMI Stan, including cell-row permutations and separate pointwise terms.
Printed source replay, completion graph ports, multiple missing entries and
callable name collisions are included. An indexed value inside an `mi()` law,
`mu[pos]` with `mu` on another response's rows, has the density of the measured
entries observed directly when nothing reads the completion, and the density
of the same gather named first when something does; partly measured, fully
measured and all-missing columns are covered. Run `julia --project=test
test/rk_completed_covariate_axes.jl`. The verified native closure is RK/PPL
`3bdbfbbbb1c82caf4acf7b6ecb5fa28e3a089c58`, StanBlocks
`e355994384d44b86108105264ae3e34e0f2a0625`, and Enzyme 0.13.209.

`rk_component_prior_inputs.jl` checks caller values used by group and HSGP
priors when their names collide with the component's own parameters. It uses
independent normalized laws, all-coordinate finite differences and full printed
source replay with native Reverse gradients. Run `julia --project=test
test/rk_component_prior_inputs.jl`.

`rk_modeled_transform_predictors.jl` checks named pointwise assignments from
modeled and completed columns as formula predictors. It retains the original
subject axis across ragged kernel likelihoods and checks independent normalized
densities, every ordinary Reverse coordinate, compiled same-model Stan, named
graph values, row permutations, bit-exact printed-source values, and
all-coordinate Reverse agreement (absolute/relative tolerance `2e-13`). A second model covers assignment chains, scalar sampled parents and
an explicit transformed-coefficient prior without completion. Run
`julia --project=test test/rk_modeled_transform_predictors.jl`; trailing filters
select the standalone blocks. It uses the same native closure listed above.

`rk_completed_transform_terms.jl` checks formula terms computed from completed
`mi()` covariates on RKBRMI: transforms of named and inline expressions, bare
expressions, a random slope, `&` operands, indexed reads, offsets and calls that
read data alone (`dot(w, w)`, `M * w`, `cumsum(w)`). Each
density and its native Reverse gradient is compared with a hand-written law, and
one model of every shape SBBRMI compiles with Stan. It also checks the
observed-only anchors against `mean`/`std`, one program for any missing mask,
the frozen, refitted and data-free replays, and the refusals. Run
`julia --project=test test/rk_completed_transform_terms.jl`; trailing filters
select blocks. Snag `bind-a-brm-model-1e6d466f`.

`rk_modeled_hsgp_axes.jl` checks HSGP terms over model-derived axes (an
assignment such as `x = exp(eta)` and a log-link predictor) with a fixed
`domain=`, and linear orthogonalization on model-derived and raw axes. The RK
graph evaluates the basis, centering and projection from the current axis
values. It checks the actual built graph intermediates, the emitted basis
law at fresh axes, independent normalized densities, every ordinary Reverse
coordinate, compiled same-model Stan, pointwise queries and their replay, row
permutations, artifact replay and complete printed-source replay. Run
`julia --project=test test/rk_modeled_hsgp_axes.jl`.

`missing_joint_covariates.jl` checks the native correlated
`mi([x, z]) ~ MvNormalCholesky(...)` block. Independent normalized density,
all-coordinate gradient and pointwise likelihood oracles cover all four
bivariate row-specific missing patterns, formula priors and frozen replay.
Other blocks check positive log-space assignments, same-named dataframe
columns, observed-only anchors, complete or entirely missing columns,
row-aligned vector locations, and fitted completion during group resampling.
Run `julia --project=. test/missing_joint_covariates.jl`; trailing filters
such as `independent` or `log-space` select focused blocks.

## Shared preparation and backend lowering

`rk_addprop.jl` checks the shared additive/proportional scale law as visible
native graph source. Unequal grouped responses, empty subjects, callable
aliases, top-level assignments and in-cell calls retain normalized densities,
all ordinary Reverse gradients, censoring and row order against independent
oracles and compiled same-BRMI Stan. Per-location scales read in the cell,
including through a binding and a scale computed from parameters and per-row
data, have the same checks. Complete printed source and artifact re-entry are
included; a scalar native-location control is checked separately.

`rk_r2d2_priors.jl` checks shared-margin R2D2M2 and joint population/contrast
budgets through native RK execution. It compares absolute normalized densities,
every ordinary Reverse coordinate, pointwise responses and complete printed
source replay with independent oracles and compiled same-BRMI Stan at physical
simplex parameters. Controls cover unequal categorical frequencies, explicit
factor design columns, a changed factor reference, sampled latent references,
partial per-margin ICCs and conflicting allocation statements. The two original synthetic formulas retain
their separate active sampled reference scales.

`rk_r2d2_monotonic.jl` checks joint and whole-predictor R2D2 budgets on
monotonic coefficients, including the same term in two predictors. It checks
the variance at two draws, coefficient and simplex transport, density and
gradient against Stan, and frozen replay on one row.

`rk_r2d2_replay.jl` checks that a frozen replay of an R2D2 budget, from the fit
or its saved state, keeps the fit's column variances: its prior density and its
predictions are the fit's on fewer rows, on one row, on constant columns and
without a fitted level. It also covers redrawn groups, a budget over a
transformed column, and a saved state from before the variances were kept.

`rk_slope_level_replay.jl` checks that a frozen replay of a random slope over a
factor needs no row of every fitted level. On rows without a level, and on one
row of each level, its coordinates, prior density and predictions are the fit's,
from the fit and from its saved state. It covers correlated and independent
slopes, one effect per level, a changed reference, priors that name a level,
integer, text and categorical columns, `x & h`, a component call, and redrawn
groups of record members. A level the fit never saw is refused, also by
`rk_design_binder` on a later design and where the fit saw one level alone. Start
values address a replay's blocks as the fit's. When a slope's factor also
groups a redrawn block, the tests compare predictions at the fitted group
effects and reopen states exported before and after the redraw.

`rk_coordinate_transport.jl` checks the public complete semantic RK/Stan
coordinate map: scalar and population coefficients, categorical reference and
cell-mean coding, grouping levels, random-effect scales and standardized draws,
categorical random slopes with fitted labels distinct from column positions
(including shared-block starts, omitted responses and stratification),
simplexes by name (RK samples Stan's simplex transform since
ReactiveKernelsPPL 0.1.377, which the file re-derives independently),
and whole correlation factors, including independent predictor blocks on the
same grouping column, and centered SBBRMI blocks (intercept, correlated, single
slope, shared `|ID|` and configured-scale families) through their exact
per-point map. Distinct nonzero points compare constrained
values, normalized densities and every ordinary Reverse gradient with compiled
same-BRMI Stan. Point/gradient round trips, input preservation and incomplete
coverage diagnostics are included. HSGP terms are paired by term and parameter;
a Horseshoe inside a component call is refused with a typed error.
`rk_modeled_random_slopes.jl` additionally compares the generated map with
its independent hand-written mapping. Run either file through the test project;
trailing filters select individual blocks.

`generated_prior_transport.jl` composes the existing public APIs to reuse a
single response-omitted Stan prior draw in an observed Stan/RK target. Runtime
constrained names select the target parameters, BridgeStan applies the target's
inverse transforms, and BRM maps the resulting point into RK coordinates.
The fixture checks four joint draws containing a GMRF with learned space/time
scales and channel correlation, correlated ordinary effects, positive/bounded
scalars, a simplex and a declared coefficient vector. Complete parameter
round trips and graph values must agree with the saved generated draw. Run
`julia --startup-file=no --project=test test/generated_prior_transport.jl`.

`spline_basis_signs.jl` checks canonical TPS/t2 projection signs, input
ownership, and frozen projections directly, and compares the `s(x)` fit over
distinct values with the fit over all rows. The spline blocks in
`rk_parity.jl` compare RK densities and Enzyme gradients with independent
oracles; `spline_parity_models.jl` holds their shared BridgeStan fixtures.
`spline_sb_parity.jl` compiles those fixtures independently and checks the
full-posterior anchors and gradients, including the distributional spline toy.

The focused preparation gates are `preparation_program.jl`,
`preparation_replay.jl`, `preparation_assignments.jl`, and `backend_plan.jl`.
`rk_modeled_random_slopes.jl` keeps modeled formula values active in both
population and subject slope designs. It covers six rows from three subjects,
censored LogNormal and Normal observations, sampled covariance and authored
priors, row permutations, independent full-density/native Reverse oracles,
compiled same-BRMI Stan, and complete source/artifact replay. Direct formula
slopes and partially completed covariates also keep their original row axes.
`rk_declared_consumer_axes.jl` checks that an explicit ragged consumer supplies
an intercept predictor's row axis even when its endpoint data are omitted.
Its observed model compares complete printed RK replay, ordinary Reverse and
an independent normalized oracle with compiled same-BRMI Stan on distinct
subject, ECG-row and response axes. Omitted-data geometry checks do not claim
native prior-draw execution.
`rk_membership_rows.jl` checks that multiple-membership intercepts use the
member columns when a response is omitted. It compares both predictors on
shorter designs through live and saved-state replay with resampled groups,
and checks the precedence of covariates and declared consumer axes.
`rk_monotonic_consumer.jl` combines sampled monotonic contrasts and an HSGP
on operation rows consumed by a subject kernel. It checks complete source and
artifact replay, independent density/all-gradient oracles, compiled same-BRMI
Stan at physical simplex parameters, and an empty subject's retained prior.
The assignment gate checks dependency ordering and distinct response row axes.
`preparation_replay.jl` checks fitted-transform replay through StanBlocks.
`shared_preparation.jl` checks categorical and group levels, callable term
shape dispatch, and explicit refusal of unsupported structured group forms.
`sbimpl_generation_concurrency.jl` checks concurrent SBBRMI construction and
immediate consumption in compiled callers, including cold and warm vector
priors, continuous and discrete mixtures, horseshoe labels and source ownership,
same-named custom modules, and valid construction after rejected input. It also
checks that generated families add no module bindings or support methods. Run
`julia --threads=4 --project=test test/sbimpl_generation_concurrency.jl` in a
fresh process.
`rk_construction_concurrency.jl` checks independent RK builds with distinct
data and layouts, then compares their first executions against analytic
densities. Run `test/setup_env.jl` to install the fixed RK pin, then
`julia --threads=4 --project=test test/rk_construction_concurrency.jl`.

`rk_bounded_source.jl` checks scalar declaration bounds and ordinary value
observations. `rk_bounded_runtime.jl` compares the original family kernels,
coordinate Jacobians, standard Enzyme gradients and full printed-source replay
with independent oracles and emitted Stan. These use the exact published
`restricted` capability pinned by `setup_env.jl`.

`rk_computed_predictor.jl` covers ordinary formula predictors consumed by a
whole-array gather, with and without an intercept and with equal or distinct
predictor/observation row axes. It checks full normalized densities, analytic
and finite-difference gradients, mapped compiled Stan, caller ownership and
complete printed-source replay on the published computed-matrix repair.

`rk_wildcard_ownership.jl` checks that wildcard coefficient defaults reach
owning predictors, skip nonowners, and retain unmatched-target and equal-
specificity errors. Its unchanged linked multi-axis model compares normalized
Normal/censored densities, standard native Enzyme gradients, mapped compiled
Stan and complete public printed-source replay.

`rk_held_out.jl` checks the migration error for the removed RK keyword,
fit-time omission, replay at full-fit draws, prior and predictive queries,
ordinal levels and the format-2 saved-state contract.

`held_out_rows.jl` checks that both backends refuse a per-row `held_out` mask
(a fit receives only the rows it conditions on, user decision `1bwqnxs`),
that a Stan replay's `held_out=` replaces the fit's
whole-response hold-outs through `reprocess`, `restan_data`, `generative_plan`
and the descriptor, and that a per-subject window fitted on its kept rows
replays onto the full data, a denser grid and a re-drawn subject with its
frozen `zscale` constants.

`ordinal_forecast.jl` checks values-free `Ordinal` forecasts with fitted levels,
new predictor row counts, restored labels, threshold-specific effects, and a
Bernoulli response on a separate axis. It compares compiled predictive draws
with valid placeholder labels and checks fitted parameter coordinates, finite
densities and gradients, all ordinal links, one-level fits, and group redraws.

`ar1_forecast.jl` checks fitted `AR1Normal` replay without the response, with
shared or row-varying arguments and with or without time gaps. It verifies
changed, unequal group lengths, fitted parameter coordinates, predictive twin
equality, conditional likelihoods, stationary starts and independent standardized
innovations at fixed fitted parameters. Fresh prior omission remains a separate
control. Run `julia --startup-file=no --project=test test/ar1_forecast.jl`;
it accepts `shared`, `varying` or `stepped` testset filters.

`ar1_normal_cost.jl` checks that one RKBRMI log-density value of a per-group
recurrence allocates in proportion to the rows: `AR1Normal` with shared or
row-varying arguments and with or without `time`, and the `@scan` written in
the cell, each at 250, 500 and 1,000 rows per group. It compares allocated
bytes, which do not depend on the host's load, and needs neither a Stan
toolchain nor a derivative backend. Run
`julia --startup-file=no --project=test test/ar1_normal_cost.jl`; it accepts
its testset names as filters.

`rkbrmi_logit_probability.jl` checks that on RKBRMI a `BetaBinomial2` or a
written `Beta(mu * k, (1 - mu) * k)` whose mean is the logistic of a
predictor stays exact through `|x| = 700`: four spellings of an
intercept-only mean, a covariate mean, and a predictor adding a group effect
gathered per row, each against 512-bit references, with linked `Binomial` and
`Bernoulli` controls through `±800`. It needs ReactiveKernels 0.1.414 and an
Enzyme Reverse backend, but no Stan toolchain. Run
`julia --startup-file=no --project=test test/rkbrmi_logit_probability.jl`.

`ar1_normal_laplace.jl` checks the sparse Laplace of an `AR1Normal` plate cell
whose hourly mean reads its series' weekly `cdar` walk, integrated with
`integrate = (:serie_w,)`. The model is Gaussian in the walk states, so the
marginal is exact: the value and gradient match a dense oracle that integrates
the public log density over the states. The problem has one component per
series, and the bytes of one gradient double with the weeks (2, 4 and 8 weeks of
24 hourly rows, three series). Run
`julia --startup-file=no --project=test test/ar1_normal_laplace.jl`; it accepts
its testset names as filters.

`rk_callable_terms.jl` checks positional/keyword formula broadcasting, including
singleton input axes, against independent and compiled Stan targets.
`rk_kernel_values.jl` checks unequal and empty grouped cells, explicit ragged
joins, lexical native callables, distinct catalogue/response axes and replay
by response column without rewriting the original BRMI.
`rk_cell_latents.jl` checks latents declared in a `@plate` cell on RKBRMI:
scalar, varying-length vector and bounded latents, and laws reading sampled
scalars or a per-cell formula predictor (`m[i]`, which needs the RK pin
`0470e9e13` or later). Each matches the compiled Stan model under `brm_coordinate_transport`
(density, gradient and the physical check), and the vector latent also matches
an independent oracle. The file also covers draws restored per cell, a latent
nothing reads (not sampled on either backend), `brm_start` addressing the
latent by name on both backends, and frozen replay onto the fit's cells and
its refusal for new cells, the refusals, and one known gap: a law reading a
top-level vector parameter at the cell (`b[i]`), which BRM's RK preparation
refuses as a per-subject linear predictor.
`rk_cell_latent_stan_spellings.jl` checks a cell latent written in StanBlocks'
language on RKBRMI, where a cell body is Julia. An `@slic` submodel call
(`z ~ toy_effects(; m = n_groups)`) and a SLIC token sized by its `n` keyword
(`z ~ std_normal(; n = n_groups)`, `normal(0.0, 2.0; n = …)`, `lognormal(…; n = …)`)
are refused with their Julia declaration in the message. The two declarations
then bind: the declared cell vector `z[1:n_groups] .~ Normal.(0.0, 1.0)`, and a
BRM component holding the submodel's body in Julia, called as
`z ~ toy_component(n_groups)`. Over two cells of unequal length, each has one
coordinate per entry per cell. Density and gradient match an independent
Distributions reading of the stated priors and likelihood.
`cell_latent_dirichlet.jl` checks a simplex per `@plate` cell
(`theta ~ Dirichlet(K, a)`, `theta ~ Dirichlet(alpha)`) on both backends. It
compares the density of the cell's coordinates with an independent reading,
and RKBRMI with SBBRMI through `brm_coordinate_transport` (value and gradient),
for symmetric, per-cell and shared vector concentrations. A concentration the
model samples takes the log-space stick frame. For it the file checks the
density against an independent stick reading at K = 2 and 3, and checks
the density against a 512-bit calculation at concentrations of 1e-3 and 1e-6,
where one weight in each cell underflows. Both backends must give matching
finite values and gradients. It also checks `Dirichlet(alpha_n .* beta)` on
SBBRMI by a push-forward of the law through Stan's map, plus starts and draws
in both frames, SVI ownership of each cell's simplex, and the refusals. RKBRMI
cannot yet size a cell from a sampled vector (`Dirichlet(conc)`); the file pins
that refusal. Run
`julia --startup-file=no --project=test test/cell_latent_dirichlet.jl`; it
accepts its testset names as filters.
`rk_jax_cell_dirichlet.jl` compares the emitted JAX density, query components,
constrained weights and gradients with native calculations. For learned
scalar concentrations it checks one- and three-component cells at ordinary
and small concentrations, including a point where weights round to zero.
ReparametrizableDistributions 0.3.2 supplies the JAX translation of
`dirichlet_log_simplex!`. Use `BRM_JAX_REQUIRE=1` with
`RK_JAX_PYTHON` pointing to a Python with JAX for the export checks.
`rk_grouped_bounded_response.jl` gathers observed rows before bounded-response
validation and keeps scalar or row-specific censoring, truncation and interval
bounds aligned with uneven/empty subject cells. Complete source replay,
ordinary Reverse, independent densities and gradients, compiled same-BRMI
Stan, invalid evidence and original bound-column ownership are covered.
`rk_submodel_values.jl`
checks paired source hooks for an empty marker with active predictor keywords,
no extra result coefficient, exact callable bindings and fresh-module replay;
an emitted entry and a bound leaf cannot share the same symbol. Two hook calls
appending one shared helper `@kernel` emit its definition once, with the
independent density/gradient oracle and artifact replay; a different definition
under that name fails before evaluation.

`rk_callable_source.jl` checks original nested callable identities supplied by
ordinary native source definitions. Ragged cells, live keyword arguments,
native Reverse, independent density/gradient oracles, ownership and complete
source replay are covered. Both ordinary assignments and uneven/empty ragged
nested helpers compare with compiled same-BRMI Stan on the published
StanBlocks caller-dimension fix `65cabef`, pinned by `setup_env.jl`.
These scoped checks do not certify complete application performance.

`rk_graph_source.jl` supplies explicit `@kernel` entries through the callable
source provider. It inspects the actual bound posterior for subject plates and
child scans, then checks complete printed and artifact replay, ordinary Reverse
and independent normalized oracles against compiled same-BRMI Stan. The
computed grouped predictor case retains an empty subject's prior and all five
coordinates while passing separately sliced inputs to the child object graph.
The pinned RK revision also supports those computed graph arguments; source
definitions or a separately prepared reader alone do not prove posterior
visibility.

`kernel_expr(bound, assign_layout(bound))` is pre-build replay text. Its calls
to qualified `KernelSpec` readers compose when `build_kernel` runs; textual
plate/scan counts therefore do not count the complete built graph. Use public
`kernel_graph(built.spec)`, `plate_body` and `scan_body` entry/body accessors.
The fixtures explicitly qualify their internal recipe predicates as frozen
revision diagnostics. The former `999451c` composition failure is repaired
on the pinned published RK `5184fe62`; provider-only controls still do not
certify the complete original application.

`rk_kernel_observation_families.jl` checks exact in-cell Student-t and
caller-owned scalar observation graphs through the original constructor
identity. Direct, grouped and separately bound child `KernelSpec` forms retain
two aligned vector arguments and a live shared scale, with normalized
independent values/gradients, ordinary Reverse, strict same-BRMI Stan,
complete source/data replay, original geometry/ownership and scalar algebra
inside the actual built observation plate. A Bernoulli-logit case preserves
integer response rows across uneven/empty cells.
`rk_observation_source_names.jl` checks the two routes by which a caller-owned
law calls a function the build module does not bind (`logsumexp`): a leaf named
from `entry`, and a law defined in the consumer's module bound as a child
graph. Each matches an independent mixture density with ordinary Reverse
gradients and printed source replay.
`rk_rebuild_types.jl` checks that fresh `RKBRMI` builds of one model (data 1,
data 2, data 1 again) share one `rk_logdensity_problem` sampler type when the
observation law calls a `const` branch kernel inside a data-bound arm: by
default for data taking the same arms, under `branch_arms = :all` for data
taking others, with values and gradients against the law written out by hand.
It fails on ReactiveKernels 0.1.289, where every build got a new type (snag
`rk-logdensity-pr-b8b1cc36`; fixed in ReactiveKernels 0.1.307 and 0.1.308).
`rk_growing_tables.jl` checks that a model with three outcome tables (ordinal
ranges, events, censored durations) keeps one density and one gradient type under
`branch_arms = :all` while its replays go from empty tables through one row to
several and reach every category, with values and gradients against the laws
written out by hand (snag `time-full-histor-84dce609`; needs ReactiveKernels
0.2.235 and ReactiveKernelsPPL 0.2.127).
`rk_nonfinite_gradient_recovery.jl` checks that one evaluation of an
`rk_logdensity_problem` whose answer is not finite, or that throws, leaves the
next gradient at a good point bit for bit what it was before, also in a
`deepcopy` taken after it. It checks both fresh and reused gradient storage
on a correlated random-effect block with a scale at 800 or 1e300, and a
rate that overflows or that a guard refuses. Each extreme point
must give a non-finite answer or throw, and the pinned Enzyme must carry the
`blas_overwritten_output` repair. It fails on Enzyme dogfood before `cb2b2b1e`,
whose reverse BLAS rules kept a `NaN` in a reused buffer's shadow (snag
`rk-logdensity-pr-a8c1995e`; the pin in `setup_env.jl`).
`rk_grouped_observation_arguments.jl` checks the equivalent outside-cell law,
grouped argument collection, explicit ragged joins, empty cells, broadcasting,
elementwise argument expressions and unchanged data ports. Each case checks
normalized independent values and every ordinary Reverse coordinate, strict
same-model compiled Stan parity, printed source replay and actual graph gathers.
Run the standalone file with optional case filters such as `joined` or `integer`.
`rk_kernel_weighted_observations.jl` checks in-cell
`weighted(family, weight, args...)` power likelihoods: SLIC token and call
forms, a cell-expression weight and a subject-shared weight over a native
family, plus a caller-owned `_rk_observation_source!` law, each with uneven
and empty cells, independent normalized values and Reverse gradients, strict
same-BRMI Stan parity and printed source replay. The weight reader must read
only data. A weighted censored Normal, in the call form
`weighted(censored(Normal(m, s); lower=lo[i]), w[i])` and the token form
`weighted(censored, w[i], normal, m, s; lower=lo[i])`, is checked against an
independent weighted clamp density, Reverse gradients, pointwise rows and
strict same-BRMI Stan parity. In-cell `interval_censored` remains
`@test_broken` on RK.
`rk_incell_censored.jl` checks an in-cell `censored(Normal(...); lower=...)`
over a ragged join against Stan, pointwise rows and NLME subject
log-likelihoods, then the same cell under a row weight against the
unweighted model: density, Reverse gradient, pointwise rows and NLME
log-likelihoods all scale by the row weights, and its density and gradient
match Stan.
`rk_incell_censored_counts.jl` checks Poisson, NegativeBinomial and
NegativeBinomial2 cells against independent count-mass and tail calculations,
including the mass at an integer ceiling. It covers lower and two-sided
bounds, uneven and empty cells, pointwise rows, Reverse gradients, printed
source replay and compiled Stan parity. A weighted count cell reads a scan
at selected days. Truncated and interval-censored Poisson and censored
LogNormal cells exercise the shared bounded-family lowering beyond censoring.
`rk_observed_graph_law.jl` checks the public inclusive threshold law's lower
and upper branches and normalized interior in that built graph, against
independent native values/gradients. The ordinary-constructor fixture
`rk_observed_callable_law.jl` uses StanBlocks' `normal_lcdf_stable` and
`normal_lccdf_stable` for both total and pointwise log densities. The original
Stan-native `normal_lcdf` derivative approximation caused three failures in
the strict gradient comparison (`inclusive-normal-eff38407`, StanBlocks
issue #59). The analytic gradient and tolerances are unchanged.

`rk_plain.jl` and `rk_statistical_library.jl` exercise BRM-owned statistical
declarations through ordinary RKPPL lowering. `rk_statistical_library.jl` also
checks the `rkppl_model(:car_icar)` / `(:car_bym2)` bodies on a graph with two
components, an island and an area without rows against an independent oracle
of the car term's law (the BYM2 scaling from each component Laplacian's dense
pseudo-inverse), and checks that the data-bound recipe brm-use documents gives
the same densities. The bodies need RKPPL 0.1.145 (the test pin is `1c40ad337`).
Run its car testsets alone with `julia --project=test
test/rk_statistical_library.jl car`. `rk_statistical_source.jl`
compares emitted reusable block algebra with the former ordinary inline
source: every statistical submodel allocates its own parameters and returns
its computed value. Scoped names such as `b_g.tau.1` map bijectively
to the hand-inlined program's `b_g_tau.1`. Prior, likelihood and full
densities agree to rounding at three points, as do all standard Reverse
coordinates. Caller ownership is preserved and complete printed-source replay
is bit-identical. Optional testset filters select individual block cases.
Graph structure checks use RK's public `recipe_inventory`, including retained
child plates and scans.

`rk_studentt_scale_priors.jl` checks addressed HSGP and group scale priors
written as `LocationScale(location, scale, TDist(df))`, with scalar data for
the arguments and truncation bounds (group restriction bounds are literals).
Keyword and positional truncation agree; normalized
truncation differs from support restriction by the independent CDF mass.
Half-laws and noncentral finite windows are compared with Distributions.jl
densities and analytic gradient differences against a Normal control. Complete
printed-source replay and caller data ownership are checked as well. Testset
filters select `HSGP` or `group`.

`rk_statistical_first_call.jl` reads all catalogue bodies inside one call
in a fresh process. It checks lazy construction, repeated lookup by identity,
an unchanged Julia world counter and refusal of unknown names.

`rk_same_world.jl` constructs an RK backend, prepares its kernels and calls
them directly inside the same function. A helper with a fitted constant
and a nested scan have analytic density and gradient checks. Two providers
emit the same helper with different captures. After a child graph changes,
only a newly built helper sees the new output. Testset filters choose one of
these. A grouped regression checks
the distinction between the authored model and its sampling overlay, and
compares the direct gradient with central differences.

`rk_prepared_data_source.jl` checks emitted categorical/ordinal preparation and
completed-covariate geometry, including declared level order, empty and
all-missing partitions, retained numerical recipes, printed replay and cached
columns that must not override source computations. Run it directly with
`julia --project=test test/rk_prepared_data_source.jl`.
`rk_factor_gather.jl` checks that categorical population effects gather their
coefficients from one level index per factor coding (treatment coding with a
leading reference zero, cell means directly, `ref=` listed first), that
predictors with identical design columns share one matrix, and the normalized
density and ordinary Reverse gradient against an independent oracle.
`rk_hsgp_domains.jl` checks fixed one-dimensional and tensor HSGP domains
against independent basis/frequency/floor calculations and normalized
same-BRMI compiled Stan values and every mapped ordinary Reverse coordinate.
It covers K=1, isotropic/anisotropic geometry, explicit normalized or bounded
hyperpriors, unchanged fixed boundaries under row rebinding, caller ownership,
actual built graph inspection, and complete printed-source fresh-module replay.
`rk_source_composition.jl` additionally combines those statistical definitions
with identity-resolved native entries and live keywords, retaining both kinds
of definitions in the ordinary source reference and complete printed replay.
`rk_leveled.jl` adds independent
categorical-reference and multinomial row-density, Jacobian and ordinary
reverse-gradient oracles. `rk_categorical_levels.jl` checks that a
`CategoricalLogit` or `Ordinal` response's labels are data (one emitted and
lowered program across label sets of one element type, on the formula and
authored-location routes), that frozen and data-free replays code rows against
the fit's levels and refuse an unseen label, that a replay keeps the fitted
class count (a design holding only some classes, or a declared level with no
rows, is scored as the fitted model, and a row's one-class held-out
probabilities sum to one), that a JAX module codes the response in
`prepare_data`, that `effect(y, term)` on a concise `CategoricalLogit(@brm(...))`
response sets the term in every class on both backends, and that the concise
form over population terms is one class block whose class count is bound data:
3 and 4 classes emit one RK, lowered and Stan program, four classes match an
independent density, and a data-free replay of a design missing a class is the
fitted model. `categorical_concise.jl` checks the class block's introspection,
its Stan program across class counts, its descriptor labels and its BridgeStan
density and gradient against an independent formula. `rk_values.jl` checks whole
predictor arrays, callable readers and distinct predictor/observation axes.
`rk_source_roundtrip.jl` supplies the shared complete-program replay check:
definitions and model source are printed, reparsed and built afresh, then
compared bit-exactly for likelihood, prior and full density at three points.
`rk_parity.jl` adds independent statistical density and Jacobian references,
standard Enzyme reverse gradients and finite-difference checks.
`rk_mixture_weights.jl` checks hierarchical mixture probabilities against
independent normalized laws and compiled Stan, every ordinary Reverse
coordinate, pointwise likelihood, complete printed replay and changed-data
reprocessing. It also covers weight-only predictors, more than two components,
named and tuple expressions, computed shared weights, shared and row-valued
probability data, invalid rows and logistic endpoints.
Run it directly with `julia --project=test test/rk_mixture_weights.jl`.
`rk_shape_scale_mixtures.jl` compares densities and gradients with
Distributions and compiled Stan, and pointwise values with Distributions.
It checks membership and changed-data reprocessing for unwrapped mixtures,
including shared and per-row LogNormal, Exponential, Weibull, Cauchy and TDist
components. It tests censoring, truncation, interval censoring and frequency
weights on `Gamma(shape, scale)` mixtures and on Gamma and Beta mixtures
written in terms of their means, plus one wrapper per new family.
Unwrapped Gamma and Beta mixtures written in terms of their means keep
the formula route.
`rk_mixture_membership.jl` checks RKBRMI's mixture membership
(`brm_output_draws(rk, …; role=:membership)`, computed from unconstrained
draws in the RK graph) against Distributions' component posteriors and
SBBRMI's `y_membership` at the same transported point, for complementary,
per-row, simplex, expression, literal and heterogeneous weights. Under
`censored` (Gaussian and Poisson) and `interval_censored` it checks each
component's CDF, CCDF or interval mass; under `truncated` and `fweights` it
checks that the density's membership is unchanged (ReactiveKernelsPPL
0.1.386).
`rk_stan_priors.jl` compares explicit shared scale/LKJ priors with emitted Stan
using a complete named coordinate map. `rk_gaussian.jl` checks the actual
ordinary Gaussian emission against analytic and mapped Stan densities and
gradients at three points and three data sizes. It checks caller-owned gradient
storage, independent copies, alternating inputs and preservation of old results.
The warmed in-place call must allocate exactly as much as the direct sampler
returned by `rk_sampler_query`. For a vector of Gaussian means it checks
that automatic preparation selected nonallocating density and gradient
kernels and the warmed in-place gradient allocates zero bytes.

Prior support and density comparisons against BridgeStan live
in `truncated_priors.jl`, `hierarchical_prior_bounds.jl`,
`prior_expression_keywords.jl`, `term_prior_bounds.jl`, and
`von_mises_prior.jl`. `backend_comparisons.jl` executes the documentation's
four-pane helper and checks the emitted Stan.
`rk_walk_prior_bounds.jl` checks restricted and truncated scale priors on
random walks, CAR fields and grouped AR walks. Random-walk densities and
Enzyme gradients match an independent recurrence, including one fitted time
with no innovations, finite data-supplied bounds and their positive-support
intersection. Printed-source replay preserves all three query densities;
normalized truncation retains its normalizing constant.
`rk_bounded_effect_priors.jl` checks bounded formula coefficients on RKBRMI:
normalized truncation, declaration bounds and Uniform support; mixed bounded
and unbounded columns; per-column matrix and factor bounds; monotonic effects;
runtime data and replay; formula labels; printed-source replay; independent
density and gradient oracles and transported BridgeStan parity.
`sbbrmi_display.jl` evaluates the displayed configured-submodel bindings and
body in a fresh module, requiring identical generated Stan and data. It covers
shared and distinct configurations, unchanged default calls, one-margin grouped
blocks (named through their family's single-margin form), and replay.
`callable_priors.jl` checks distribution-factory shape registration and a
complete-call Stan AST translation against the original Julia factory's
density.
`term_prior_semantics.jl` checks that both backends reject unmatched or
ambiguous term-prior addresses and that the most specific address resolves.
`stanblocks_term_prior_semantics.jl` checks custom simplex densities through
BridgeStan and prior-only RNG draws, alongside unchanged Dirichlet spellings.
Two consumer modules define a simplex family of one name. The file checks that
each model uses its own module's density and draws, for `mo1`, `mo` and a
grouped `mo`, that a StanBlocks builtin keeps precedence while the name of a
StanBlocks Julia function does not, and that the printed model reads back.
`adaptive_centering_public_api.jl` exercises ordinary scalar, shared-ID `K=1`,
and correlated `K=3` blocks through the public wrapper at both compiled endpoints.
It checks scalar/per-cell controls, independent BridgeStan scale/correlation
queries, map/Jacobian/inverse/density and all gradients, restoration/copy isolation,
and every cell's 11 candidate losses against an independent weighted-correlation
oracle at zero, mixed and one source controls. It tests the fixed-frame scoring
proxy; it does not measure online window winners or sampler convergence.

`julia --project=test test/online_centering.jl` checks the observations passed
to WarmupHMC from actual SBBRMI and RKBRMI gradients. It exchanges the weak
and strong groups' standard errors, checks the prior-only group's curve, and
transports a correlated block between seeded controls. A sampler test can
reuse the fitted target and its cell addresses as follows.

```julia
include("test/online_centering_fixture.jl")
using BayesianRegressionModels
using .OnlineCenteringFixture: prepare, scalar_model, wrap
fit = prepare(RKBRMI, scalar_model())  # or SBBRMI
controls = [c.level == "strong" ? 0.75 : 0.2 for c in fit.schema.cells]
adaptive = wrap(fit, controls)
```

`adaptive_centering_cells.jl` reconstructs the wrapper's map from the public
plain-data `adaptive_centering_cells` rows, without reading BRM's internal
block types or mapping helpers. On both backends it checks population,
random-effect, HSGP basis and grouped-level, `car` and `cdar` rows. On SBBRMI it also checks
exact totals with constant or group-level design columns, totals beside other
families, and S2Z contrast endpoints or interior group-coordinate frames.
The reconstructed map and log-Jacobian must match the wrapper, its density
must match, and its finite-difference gradient must match the wrapper's AD
gradient. For the RKBRMI shapes whose wrapped gradient `rk_adaptive_centering.jl` or
`rk_adaptive_hsgp_centering.jl` checks, it compiles none. Row order and labels must agree with `adaptive_centering_controls`.
Run `julia --project=test test/adaptive_centering_cells.jl`, optionally with
testset substring filters such as `"grouped HSGP level rows"`, `"exact totals"`
or `"S2Z"`.

`adaptive_centering_scales.jl` checks `adaptive_centering_scale_table` and
`adaptive_centering_log_scale`, an HSGP cell's floored log scale from its row:
against the row's formula written out and against the wrapper's own scale, for
every spectrum and kind of hyperparameter; the refusals of unknown rows; and the
C++ and JAX that ReactiveKernels emits for them against the native values, with
the JAX gradients. The C++ check needs a C++17 compiler and the JAX check a JAX
Python (`RK_JAX_PYTHON`).

`adaptive_population_centering.jl` covers population cells (snag
`adaptive-centrin-fe1c24fa`): one cell per population coefficient whose prior
scale is a parameter (R2D2, `Normal(m, s)` with a sampled `s`, Horseshoe), on
both backends. It checks which coefficients get a cell and in what order, that
each compiled scale is the scale Stan computes, that RKBRMI reads the same cells
and scales as SBBRMI, and that the wrapped map equals the `population = false`
wrapper evaluated at the point mapped by each cell's pair map, plus log density,
finite-difference gradient and inverse. It also checks that random-effect cells
read a population cell's model value, that the two backends agree on matched
coefficients, projections and control labels under a joint R2D2 budget with
population adaptation on and off, the learned order with population cells,
the `:pop` control rows, `:midpoint` and `population = false`, and a WarmupHMC
run that is checkpointed and resumed.

`adaptive_centering_learned_order.jl` covers `ranef_order=:learned`, where
each group's triangular order follows its controls (snag
`correlated-kreis-15564811`). Its synthetic half needs no Stan model: it checks
the map at both compiled endpoints against a dense `cholesky(P*Sigma*P')`
reference, plus the inverse, a finite-difference log-Jacobian and the Enzyme
gradient. With every group in declaration order, the map, Jacobian, inverse
and scoring frame must equal the per-pair joint wrapper (ordinary, R2D2, HSGP
and scalar cells). The window rule is checked against an independent
re-implementation. The compiled half checks a `K=3` block at both endpoints
against BridgeStan's own `diag(tau) * L`, the `adaptive_centering_controls`
report, copy isolation, the declared fallback of a model without a correlated
block, and a short WarmupHMC run that is checkpointed and resumed.

`adaptive_centering_blockwise_gradient.jl` covers the block-level reverse pass
that BRM's WarmupHMC/Enzyme extension runs for an ordinary plan wider than
`K ≤ 2` and for a joint plan whose cells are all Gaussian random-effect pairs
(snag `warmuphmc-adapti-e35d58ad`). On compiled toy models (three margins,
a stratified `gr(g, by = b)` block, known correlations and SDs) it checks which
plans take that pass and which keep WarmupHMC's generic per-pair path (Student-t
mixing, HSGP cells), that the log density equals the generic path's exactly and
the gradient to rounding, and that the pass allocates under a quarter of what
the generic path does. It also checks the candidate-scoring frame, which builds
a Gaussian block's factor once per block, bit for bit against the per-level
frame.

`adaptive_centering_blockwise_widths.jl` sweeps that pass over block widths from
1 to 12 margins and four kinds of derived scale on a toy Gaussian density, with
no Stan toolchain. It checks that each plan takes the pass, that its log density
equals the generic path's exactly and its gradient to rounding, that both agree
with central differences, and that inputs are unchanged. A width has to be
checked on its own: the pass works at four margins, and at five Enzyme raised
`EnzymeNoTypeError` until the repair in Enzyme `6053067f`. The test bootstrap
pins `cecb571a`, which contains that repair and declares libEnzyme `7f23cb72`.

`adaptive_hsgp_centering.jl` checks pilot-selection under spectral underflow,
the partial-coordinate Jacobian, StanBlocks/BridgeStan density and gradient
consistency, physical constrained quantities, and the
distributional model's two distinct zero-mean HSGP bindings.

`adaptive_hsgp_level_centering.jl` checks online adaptive centering of a
grouped HSGP mapped across its levels: `hsgp(x...; by=g, cor=Omega)` (sampled
`LKJCholesky`), a known correlation matrix, per-level amplitudes and length
scales through hyper-predictors, independent levels with per-level
amplitudes, an anisotropic term, and the term beside a correlated
random-effect block and an ungrouped HSGP (snag `adaptive-centeri-11062238`).
Per compiled model: the metadata (one level block per term, weight layout,
correlation, scale roles), the reference factor `C_b = diag(s_b) * L` against
the compiled model's own level weights (`<term>_beta_scaled`), the wrapper's
map against a materialized triangular reference, `log|J|` by central
differences, the inverse, the density identity, the Enzyme gradient against
finite differences, and that `c = 1` samples the level weights themselves. It
also checks the learned-order wrapper, the controls report, the multigroup
refusal and a short `adaptive_warmup_mcmc` run on the two-axis shape.

`adaptive_centering_window_transport.jl` checks that WarmupHMC's window-end
transport keeps every cell's model point when an earlier cell's control
changes (snag `read-brm-s-ordin-8860f258`). Those are a correlated block's
later margins, a nested grouping's cells, the joint wrapper's Student-t
margins and a correlated grouped HSGP's later levels. It replays the boundary in WarmupHMC's order (snapshot of the old
pairs, new controls, the plan's `synchronize!`, transport) and also runs
WarmupHMC's own `find_reparametrization!` on the nested model, against a
`deepcopy` of the old map. Per shape it checks:

- the snapshot still computes the old map, bit for bit;
- the transported point has the old model point;
- a cell whose own control did not change keeps its coordinate;
- the scoring frames read the new controls;
- a rollback restores the old map;
- a synchronization that changes no control keeps the accessors.

`adaptive_bounded_scales.jl` checks that online adaptive centering reads
`Uniform(a, b)`-bounded HSGP length scales and SDs, and cdar SDs and
persistences, through Stan's own `lb`/`lub` transform. It also reads the
`<lower=fmax(0.0, L)>` declared by a `truncated(D; lower=L, ...)` scale prior
whose `L` is `length_scale_floor`, a data scalar or arithmetic over them
(`2 * length_scale_floor`), per axis for an anisotropic term, as StanBlocks
evaluates it (`ModelOutput.constraint_values`). Because the wrapper's density identities hold for any
function of those coordinates, each compiled model that adapts first compares
the physical value every cell reads with BridgeStan's `param_constrain`, then
checks the wrapper identities. A bound-independent oracle checks that a
`truncated(LogNormal(0, 1); lower=length_scale_floor)` prior wraps exactly like
the default floor plus one constant.

`adaptive_car_centering.jl` checks online adaptive centering of the areal
`car(area; edges, type=:icar | :bym2)` field: one cell per area, its `phi`
under `:icar` and its `theta` under `:bym2`, centred on the area's total (the
predictor's intercept plus the area's spatial component; `phi` stays
standardized). It resolves the cells and the intercept against the compiled
model, checks the transform, Jacobian and inverse against an independent map
written from the emitted law, checks that `c=1` is BridgeStan's transformed
`effects` (`:icar`) or the intercept plus them (`:bym2`; islands and areas
without rows included), checks candidate-frame invariance and Enzyme
and finite-difference gradients, checks car cells beside a correlated
random-effect block in the joint and learned-order wrappers (each family maps
as its own wrapper does), the controls report, the cdar refusal and the
generated-field skip, and runs one short online warmup on a data-rich lattice.

`adaptive_centering_threads.jl` differentiates the ordinary, joint (ordinary +
R2D2 + HSGP), learned-order (`ranef_order=:learned` over the joint cells),
S2Z, HSGP-only, cdar, scalar (total / S2Z cell) and car wrappers, car
cells and grouped HSGP level cells (a sampled and a known level correlation,
per-level amplitudes and length scales) inside the joint and learned-order
wrappers, and a Student-t block (each
level's factor scaled by its mixing weight) inside both, on
three concurrent tasks while a fourth forces collections, in a child Julia
started with four threads; the child must exit cleanly and every gradient must
bitwise-equal its single-threaded reference. On Julia 1.10, Enzyme's reverse
pass corrupted Julia's GC whenever an accessor allocated a work vector, read a
struct holding vectors in its row loop, reached two `_block_location`
instantiations, or passed a car cell to an outlined call (even in the car-free
`joint` case): the process segfaulted in `getindex` or aborted with "GC error
(probable corruption)". Synthetic blocks only; no Stan toolchain. The stress
loop and child launch live in `threaded_gradient_stress.jl`, shared with the
gate below.

`rk_enzyme_threads.jl` runs the same stress, 15 seconds per case, over
native-Reverse RK gradients (`rk_logdensity_problem` for correlated random
effects, an HSGP with a modeled log-scale, a logit GLM and an `@plate for`
population-PK cell; the NLME batched, compact-cell and η-Hessian entry points).
It is known broken: Enzyme's reverse pass corrupts memory when another thread
runs GC, measured on Julia 1.10 and 1.12 — the same upstream defect, reproduced
without BRM by a plain `@rkppl` random-effects model (Enzyme snag
`julia-1-10-concu-152a4415`; `reactivekernels-use` §7ao). It then records one
`@test_broken` without stressing; `BRM_STRESS_KNOWN_BROKEN=1` runs the stress,
which is the BRM acceptance check for that upstream fix.

`stanblocks_preservation_corpus.jl` compares fourteen representative models'
emitted SLIC/Stan, prepared data, metadata, and frozen replay against an external
baseline artifact. Capture the artifact on the implementation base, then use
that same file when checking the refactor:

```sh
BRM_SB_PRESERVATION=write BRM_SB_PRESERVATION_FILE="$TMPDIR/brm-sb.bin" \
  julia --project=test test/stanblocks_preservation_corpus.jl
BRM_SB_PRESERVATION=check BRM_SB_PRESERVATION_FILE="$TMPDIR/brm-sb.bin" \
  julia --project=test test/stanblocks_preservation_corpus.jl
```

The artifact is intentionally untracked. The comparison normalizes only the
absolute test-source path embedded by StanBlocks; it retains model text and
parameter identities.

`laplace_declared_gaussian.jl` checks automatic and explicit integration of
declared independent Normal vectors. It compares heterogeneous fixed priors
and sampled means/scales against closed-form Gaussian marginal values and
finite-difference gradients at several points. Nonlinear Normal observations
exercise the diagnostic and implicit gradient; mixed generated effects,
retained subsets, independent copies, prior dependencies, whole-vector width
screening and linear sparse storage cover structural behavior.

`laplace_mode_floor.jl` checks the mode search's rounding floor on the
whole-model, structured, sparse and matrix-free problems. One Poisson effect
starts far up an exponential's slope, where the decrement stops shrinking
fourfold with a gradient near 100: the value must be the Laplace formula at a
BigFloat oracle's mode, and the gradient must match central differences. An
effect beside an intercept of 1e6 has a real floor above `tol`, which must still
stop the search. Run it with `julia --project=test test/laplace_mode_floor.jl`.

`laplace_mode_overflow.jl` checks a saturated exponential against the gradient
and curvature of the latent's normal prior. At shift 1000 both the exact and
matrix-free solvers must return the analytical marginal and the shift prior's
score of −1000. A separate observation gives both solvers an improving trial
with a finite density and a slope too large for `Float64`. In ordinary and
sum cells, only the affected component backtracks. The test also checks the
sequential fallback, conditional stationarity, marginal gradients and repeated
evaluations.

`rk_binary_link_tails.jl` checks RKBRMI's Bernoulli and Binomial densities
and first derivatives under cloglog and probit links, including an observed
zero where the probability rounds to 1. It also tests saved programs, a
gathered probability, a direct probability read, C++ emission and JAX parity.
Set `RK_JAX_PYTHON` to a Python with JAX and run
`BRM_JAX_REQUIRE=1 julia --project=test test/rk_binary_link_tails.jl`.

`rk_fused_negation.jl` checks that RKBRMI writes a model value's unary negation
as the fused broadcast `(-).(x)`: the printed program parses back to the one
RKBRMI runs, and the joint gradient of a model-scope `exp.(-exp.(eta))` is the
priors' score where `exp(eta)` overflows, not `NaN`. A fitted state exported
with the earlier `-x` replays and re-exports the fused program; any other
change of the statement is refused. Run it with
`julia --project=test test/rk_fused_negation.jl`.

`laplace_domain_errors.jl` puts a logarithmic support boundary across a Newton
trial in ordinary and sum cells, with exact and matrix-free solvers. It checks
that the affected block backtracks while an independent block takes its full
step, including the coloured fallback. Accepted curvature, conditional
stationarity, marginal gradients, invalid starts and subsequent valid calls
are checked too. A programming-error control must still throw. Run it with
`julia --project=test test/laplace_domain_errors.jl`.

`laplace_gradient_nonfinite.jl` evaluates a finite marginal whose gradient is
not (an infinite third derivative at a converged mode) in an ordinary cell, a
sum cell and under matrix-free algebra. It checks the `nonfinite_gradient`
counter, the warning's named term, the closed-form value and the central
difference, and that a target materialized from a plan starts at zero. It also
pins a `log(erfc(t))` cell with its modes near `t = 19` in the same three
configurations: the gradient is finite, matches central differences and counts
nothing. That one needs an Enzyme whose libEnzyme build is `2b1f1cfe` or later
(`setup_env.jl` pins dogfood `07842f2`, libEnzyme `fce75191`); with an earlier
build its third order is NaN.

`formula_matrix_products.jl` checks data-matrix contraction with formula
predictors and elementwise combinations of them: compiled Stan values and
gradients, native RK values and gradients, SBBRMI sum-to-zero blocks, replay
onto square designs, repeated group labels, linked and population-only
predictors, forward reads, and the existing explicit row-scaling semantics.
Run `julia --startup-file=no --project=test test/formula_matrix_products.jl`.
`matrix_vector_assignment.jl` covers the neighbouring declared-vector and
derived-coefficient products, likelihood arguments and component calls.
`rk_matrix_offset.jl` checks named and inline matrix-vector offsets beside a
bounded formula coefficient, equality with a separately added predictor in
density and gradient, fitted replay onto a square design, declared-vector
density and finite-difference gradients, compiled Stan parity, and incompatible
row counts.

`rk_offset_reductions.jl` checks scalar reductions of operator-produced numeric
vectors in RK formula offsets. It compares a PMF-derived interpolated walk with
the separate-predictor formulation in values, coordinates, normalized density
and Reverse gradients, and checks bounded coefficient addressing. Independent
density and finite-difference oracles cover the supported reductions, inline
keyword operators, replay and component scopes. Vector-valued, dotted and
`dims=` reductions cannot silently become scalar offsets; explicit gathers of
vector-valued sums remain valid. Run it through `test/run.jl` with the neighboring
offset files and `cumulated_hsgp.jl`.

`matrix_call_products.jl` checks a data matrix times a call result: a Julia
function, one with keywords, a StanBlocks `@deffun` operator, a likelihood
argument and a forward read, with RK values and Enzyme gradients against a
Julia reference and finite differences, replay onto taller and square designs,
compiled Stan values and gradients, and the cases that keep row scaling (three
entries, a square design, a call that fails on the placeholder values).
It also checks EpiRenewal's delay of a parameter-derived Gamma PMF, scaling
and background addition around that call, direct PMF products, nonzero
history, and a warning when the probe cannot obtain a numeric shape.
Computed vector literals, including forward reads, feed ordinary Julia calls
and retain their product on replay.
`matrix_keyword_products.jl` covers explicit and default keyword calls through
EpiRenewal's renewal operators: literal, filled and data histories, direct
products, nested delays, function kernels, independent patches and coupled
patches. RK and compiled Stan densities and first gradients are checked
against an independent high-precision recurrence and convolution, with square
replay designs. Run these related checks in one process:
`julia --project=test test/run.jl matrix_call_products matrix_keyword_products changelog`.

`matrix_operand_products.jl` checks that bare `*` with a matrix operand is
Julia's `*` (decision `0qvzfus`): a data matrix times a model matrix, the
transposed model-times-data form, a forward-declared operand, a square data
matrix times a non-square model matrix, declared matrix parameters on either
side, a model matrix times a model vector, two function results, and a later
contraction whose construction-time probe reads such a product. Square and
same-size shapes are the matrix product too, with the warning that names their
0.2.x elementwise meaning; `.*` scales rows; a product Julia does not define is
refused at construction, naming `.*` where the shapes broadcast. RK densities
and Enzyme gradients are checked against independent oracles, the
declared-matrix products also on SBBRMI against BridgeStan. Run it with
`julia --project=test test/run.jl matrix_operand_products matrix_vector_assignment`.

`plate_derived_matrix_products.jl` checks bare `*` whose matrix operand is
known only once the model is finished, times a vector (snag
`rkbrmi-plate-der-ba22f660`): `stack(cells) * exp.(w)` from `@plate` cells,
a square matrix (Julia's matrix-vector product, built without a warning
from 0.3.0) beside its explicit `.*`, an AR(1) `@scan` per
direction laid out as a matrix and exponentiated, a matrix declared below
its product, a scalar a call reveals times a model matrix, merged fragments
in either order, the builder's decision for a function passed by name in a
model without a plate, and a refused product of mismatched shapes. RK
densities and Enzyme gradients are checked against plain-Julia oracles on
synthetic data. Run it with
`julia --project=test test/run.jl plate_derived_matrix_products plate_output_matrix_products`.

`rk_range_colon_reads.jl` checks a range read in a block that also indexes
with a bare `:`, which the macro binds as a column: rows and columns `a:b` of a
model matrix (`a` and `b` numbers bound as data) in a likelihood and in
model-scope assignments, a literal `M[2:3, :]` in a likelihood, and a declared
vector read by `v[a:b]`. RK densities and Enzyme gradients are checked against
plain Julia and central differences, a replay with new `a` and `b` reads other
rows, and the model prints each range as written. Literal range slices in
model-scope assignments (`s = sum(M[2:3, :])`, `s = sum(M[:, 2:3])`,
`s = sum(v[2:3])`) are checked the same way; ReactiveKernelsPPL reads them as
slices from 0.1.400 (snag `rkppl-literal-ra-386ee72e`). Run it with
`julia --project=test test/run.jl rk_range_colon_reads changelog`.

## Stan data rebinding

`sb_rebind_guard.jl` checks the StanBlocks errors for stale preprocessed
columns, including descriptor calls and rewritten models. It evaluates a
fixed draw in BridgeStan before and after replay. Run it alongside the
group-index cross-validation check with
`julia --project=test test/run.jl sb_rebind_guard sbbrmi_cv_stan_data`.

## One-time bootstrap

Use `test/setup_env.jl` as the single bootstrap entry:

```sh
julia --project=test test/setup_env.jl
```

The script materializes every external dependency at an exact full-SHA revision
in this host's package store,
`~/.local/share/BayesianRegressionModels/package-sets/<pkg>-<sha12>`
(`BRM_TEST_PACKAGE_STORE` overrides the directory). ReactiveKernels
contributes `packages/ReactiveKernels` and its siblings from one checkout.
Keep the whole checkout for the C++ fixtures under `benchmark/`.
`ReactiveKernelsPPL` has its own repository,
[`nsiccha/ReactiveKernelsPPL.jl`](https://github.com/nsiccha/ReactiveKernelsPPL.jl),
and its own pin. When the ReactiveKernels pin moves, move it to an RKPPL commit
whose `[compat]` admits that ReactiveKernels. Its history is the filtered
`packages/ReactiveKernelsPPL` history, so an RK commit from before the split
has an RKPPL commit with the identical tree. All
developed paths enter one resolve on Julia 1.10, where `[sources]` in
`test/Project.toml` is ignored. A dirty shared checkout is never used as the
source of truth: an exact revision is checked out deliberately, so the
environment does not drift with local branches.

Setup develops the exact paths in a temporary project without `[sources]`
to avoid a URL/path conflict on Julia 1.11 and later. It copies any existing
test manifest into that project and replaces the test manifest only after
instantiation succeeds. It then activates `test/` for the libEnzyme preferences
and precompilation. Setup never writes `test/Project.toml`, so stopping it
at any point leaves local pin edits and comments intact.

Every pin first checks `~/.local/state/kb-agents/git-mirrors/<Name>.jl.git`.
When that mirror contains the exact revision, materialization uses it without
contacting GitHub. An absent mirror or missing revision falls back to the pin's
public origin. Mirror paths are derived from the pin list, so adding a dependency
needs no separate mirror entry. Existing exact cached checkouts are reused.

The store sits outside the checkout because Julia rejects a compiled image built
from another source path. With a dependency at one stable path, a fresh worktree
or job on the same pins reuses the images of those pins and their dependents, and
rebuilds only BRM and its extensions, whose source really is that checkout's. Four
things follow from sharing it across every run on a host:

- **A checkout is read-only and never rewritten.** A fresh mtime rejects an image
  even over identical bytes, and an edit would reach every run on the host. To
  try a change to a pinned package, develop your own checkout of it instead.
- **Each checkout holds one commit.** Its `.git` answers `git rev-parse HEAD`, and
  it has no history to ask about. Read history from the mirror or the package's
  own repository.
- **Two runs may materialize one pin at once.** Each builds its own scratch
  directory and renames it into place, and the later run validates the earlier
  run's checkout and discards its own.
- **An unused checkout is evicted.** Setup removes checkouts it has not used for 14
  days, recorded in the store's `.last-used/`, and anything a killed run left
  after a day. It touches no other name. If a test run says a package at a store
  path is missing, its checkout was evicted: re-run `setup_env.jl`.

A `test/.bootstrap/` left in an existing worktree is no longer read, and is safe
to delete once that worktree has re-run `setup_env.jl`.

The offline regression checks use small local Git repositories:

```sh
julia --project=test test/dependency_floors_test.jl
```

Running `setup_env.jl` writes `test/Manifest.toml`, which is deliberately **not** committed (the
root `.gitignore` covers `Manifest*.toml`). Re-run `setup_env.jl` on a new
machine, after changing a pin, or when an existing ignored manifest still points
at an older dependency checkout.

`BridgeStan` needs the BridgeStan C++ sources in addition to the Julia package.
`BridgeStan.jl` finds them via `$BRIDGESTAN`, falling back to
`~/.bridgestan/bridgestan-<version>`, and downloads them if neither exists.

## Why each constraint exists

Every one of these was paid for by a failed resolve; none is stylistic.

- **`WarmupHMC` uses an exact published source revision.** The required
  maintained line is newer than its registered releases. `setup_env.jl`
  supplies that checkout together with the maintained Pathfinder revision,
  retaining the target's own `logdensity_and_gradient` and bounded
  `save_trace=false` diagnostics. Julia 1.10 ignores `[sources]`, so both
  checkouts must enter the bootstrap's batched resolve explicitly.
- **`RecipesBase` comes from the maintained Plots monorepo.** The bootstrap
  materializes that repository's exact public revision and develops only its
  `RecipesBase` subdirectory. This retains current RecipesBase 1.4 with
  Julia 1.10 support; it does not add Plots to the test environment.
- **`PrecompileTools` uses the matching maintained current line.** Its exact
  source retains the Julia 1.10 compiler interfaces alongside the current
  runtime path. Supplying it explicitly keeps the RecipesBase closure current
  on the package's supported Julia versions.
- **`StanBlocks` must be a checkout, not a release.** BRM does not precompile
  against registered StanBlocks; it fails inside a `@deffun` in `src/sbimpl.jl`.
  Configured `gp` / `hsgp` term priors additionally require StanBlocks
  `10529af04d42a330df383864059c2b61a11d9480` or later. Older checkouts trace
  the spliced term model before its keyword data are bound and fail on an
  unresolved `omega2`. StanBlocks is unregistered; both sides of that historical
  fix reported version `0.1.5`. The bootstrap records the current exact source
  revision as well as the package's compatibility floor.
  `hsgp(x; cov=:periodic, period=…)` additionally needs StanBlocks
  `bec23bc3c52303ebde60a026af48c435e4c81330` or later, which registers the
  `log_modified_bessel_first_kind` builtin its spectral weights call (older
  checkouts fail at transpile with `Could not find
  log_modified_bessel_first_kind …`); `test/gp_hsgp_periodic.jl` is the gate.
  Sampled values used only in another parameter's support additionally require
  `67767349bb1e9b05a50fdd1c05e0a8cf878e43e5` or later (landed in
  `e2b2fa952ebbd550016ff6cb85d11b0f4482aba1`). Earlier activity analysis drops
  those dependencies; `test/hierarchical_prior_bounds.jl` exercises this case.
- **`Treebars` belongs in the resolved source closure.** It is an unregistered
  *transitive* dependency of WarmupHMC, which pins it with a `[sources]` entry —
  ignored on 1.10, same as above. Without a path the resolve fails outright with
  `Treebars [e1e568c4] has no known versions!`. `Pkg.develop` can only fix a path
  for a *direct* dependency, so Treebars has to be listed in `test/Project.toml`
  as well; that entry is transitive plumbing, not a test dependency.
- **`Enzyme_jll` 0.0.302 is excluded.** That binary, which Enzyme 0.13.211
  requires, can segfault (signal 11) in `getindex` inside the reverse pass on
  Julia 1.10 when a differentiated function returns a freshly allocated array,
  such as an index-vector gather
  ([EnzymeAD/Enzyme.jl#3776](https://github.com/EnzymeAD/Enzyme.jl/issues/3776);
  the fix ships in a later `Enzyme_jll`). Native Reverse gradients that read a
  grouped effect as `draws[indices, margin]` crash with it; measured on the
  public random-effect block of `rk_coordinate_transport.jl`,
  `rk_retained_transport.jl`, `rk_modeled_random_slopes.jl` and five
  `rk_values.jl` testsets, all of which pass on 0.0.301. `Enzyme_jll` is a
  direct dependency here only to carry `Enzyme_jll = "< 0.0.302, >= 0.0.303"`,
  which excludes that historical failing binary. The current dogfood setup
  additionally selects the native build declared by the pinned Enzyme source;
  an allowed stock JLL alone does not establish that the required repairs load.
- **Enzyme is the ecosystem's `dogfood` line and needs its declared
  libEnzyme build.** BRM's RK cell gradients need repairs no registered Enzyme carries:
  a nested-NLME totals cell reads an `hcat` design built from views at its
  rows, which registered Enzyme rejects with `IllegalTypeAnalysisException`
  and dogfood `d37cb0b4` differentiates (Enzyme snag
  `native-reverse-t-6d51cae6`; user pick on BRM decision `0n0kgfh`). The
  sparse Laplace's ordinary `@plate` cells take their Hessian blocks through
  RKPPL's forward-over-reverse compact-cell AD. This requires both the
  static-activity repair from `7a886d9` (Enzyme snag
  `static-reverse-s-f9483e9c`) and the augmented-helper JIT-symbol repair
  (Enzyme snag `forward-over-rev-188051dc`), which preserves the `digamma`
  partials used by negative-binomial cells. Strict partition gradients
  need `a6458e9c` for constant plans and compact overlays; the ordinary
  Reverse fixtures do not enable runtime activity. The exact pin and declared
  libEnzyme build come from `setup_env.jl`. The pin includes `3a89b497`'s compact
  nested-AD overlay repairs for sum factors and the dynamic-call Hessian
  repair needed by lower-bounded completion geometry. It also repairs
  positive-tail `erfcx` derivatives through third order (Enzyme snag
  `erfcx-positive-t-db1c8c84`), required by scaled-tail likelihoods in the
  embedded Laplace. Its libEnzyme also repairs the integer-division fold
  that prevented grouped-HSGP partition gradients from compiling on Julia
  1.10 with default bounds (Enzyme snag `enzyme-type-anal-b401ef8f`).
  `setup_env.jl` materializes the pinned dogfood commit from the KB host's
  Enzyme mirror when available, develops its nested `lib/EnzymeCore`
  from the same commit beside it (Pkg 1.10 ignores Enzyme's `[sources]`; registered
  EnzymeCore lacks `set_atomic_add`), and runs the KB resolver's
  dogfood-libEnzyme step: it points the selected `Enzyme_jll` at the declared
  libEnzyme build through the ignored `test/LocalPreferences.toml` and
  prints `KB-DOGFOOD-LIBENZYME <commit> llvm<M> <dir>`. The resolver checks
  that the build is available for the host and Julia version;
  otherwise setup refuses rather than load the stock library, whose Reverse
  gradients the build fixes (skill `enzyme-use`). Check a running process with
  `Enzyme.dogfood_libenzyme().matches`.
- **All `develop` paths go in ONE `Pkg.develop` call.** Resolution has to
  satisfy them together: the unregistered BRM root, the external source
  pins, the nested ReactiveKernels packages and Enzyme's EnzymeCore. Developing
  StanBlocks by itself fails with `expected package
  BayesianRegressionModels to be registered`, while omitting a source-only or
  nested package produces the same error for that dependency.
- **Setup precompiles after resolution.** `setup_env.jl` suppresses
  instantiate's automatic precompile and explicitly runs `Pkg.precompile()`
  once after resolution. Host CPU and memory budgets still apply. See the
  `precompile` skill for current runtime policy and stall diagnostics.

## Why not `Pkg.test`

Use the explicit bootstrap and `test/run.jl` runner. There is deliberately no
`test/runtests.jl` or root `[targets]` test declaration:

- `Enzyme` and `WarmupHMC` are root `[weakdeps]`. The tests need their exact
  maintained source closure and Enzyme's declared native build, which the
  bootstrap prepares together. A registry-only sandbox does not supply these
  inputs, and Julia 1.10 ignores `[sources]`.
- A `test/Project.toml` already takes precedence over `[extras]`/`[targets]` on
  every supported Julia version, so the test dependency list lives there.
  The root's optional source overrides also appear in `[extras]` because Pkg
  validates `[sources]` against `[deps]` or `[extras]`, not `[weakdeps]` alone.
  Those entries have no test target and retain their weak runtime status.

These files illustrate why this environment exists — they fail at their own
`using` line under `julia --project=.`, before any BRM code runs:

| file | needs beyond the root project |
| --- | --- |
| `test/adaptive_centering_bridgestan.jl` | `WarmupHMC`, `Enzyme` |
| `test/adaptive_centering_warmuphmc.jl` | `WarmupHMC`, `Enzyme`, `DifferentiationInterface` |
| `test/plate_stress.jl` | `BridgeStan` |

There is no CI workflow for these on purpose: they need `stanc` and a BridgeStan
toolchain, so a GitHub Actions job would be red by construction.
## Prior-regime fitted geometry

`rk_prior_regimes.jl` checks omitted responses with fully generative priors:
native fitted execution has zero coordinates, while bound baseline observations
keep their inference ancestors. Controls cover normalized compiled same-BRMI
Stan, ordinary native Reverse, full source/artifact replay and input ownership.
Both backends start a fully generative program at the empty point, transport
pairs the empty layouts, and an initial value is refused by name.

`rk_restricted_prior_regimes.jl` checks the exception: a restriction whose mass
varies with a sampled argument keeps that parameter and its direct or transitive
sampled dependencies. It compares normalized density and Reverse gradients with
independent oracles and compiled same-BRMI Stan after coordinate transport.
Unrelated priors and omitted responses stay out of the fitted target. Fixed
restrictions, variable-scale half-Normal restrictions and normalized `truncated`
laws remain generative. `rk_prior_draws.jl` covers joint prior laws, seeded replay
across designs, Stan at fixed physical parameters and the explicit refusal of
native draws for moving-mass restrictions or sampled declaration bounds.

## Bounded sparse Laplace acceptance

`laplace_cell_hvp_width.jl` checks that a cell's Hessian block compiles at a
bounded Enzyme batch width: batched blocks and the whole target's value and
gradient against one batch over every direction, finite differences of the cell
gradient, a 129-direction cell at the same width, a batched group's move to
reverse over forward at that width, and the plan's and problem's Treebars
reports. It needs Treebars and the Enzyme dogfood line.
`laplace_width.jl` checks structural screening before derivative preparation,
deterministic whole-term selection, forced conflicts, correlated margins,
exact Gaussian retained-set values and native Enzyme gradients, local sum
directions, and the zero-integration target/draw/Pathfinder/ladder workflows.
Its independent Gaussian oracle integrates the same selected coordinates of
the full pointwise model; it does not compare different marginal targets.
`laplace_plan_reuse.jl` checks that prepared plans still avoid new AD preparation
and give independent targets when a strict subset is retained.

The measurements in `research/sparse_laplace_factors/*_2026-11-02.tsv` use
Julia 1.10.12 on a Linux fleet host, one CPU per process, RK
`5e9d2d03818ba5c8ef7d6d068fef42101f902d0e` (0.1.52 / PPL 0.1.55), Enzyme
`5325554cab66d13ab34c22ec502fd00759ffdcf7` and libEnzyme
`782c9d95efd9895e380c451ea9975cde1c197219` (LLVM 15). Each point runs in a
separate process under `/usr/bin/time -v`; `external_peak_rss_kib` is that
independent measurement. `allocated_bytes` and `seconds` cover the warmed
operation; process peak RSS includes Julia, package loading and compilation.
Concurrent host load makes these short timings descriptive, not a speedup
comparison.

Three probes separate the costs:

- `pattern_scaling.jl` measures only footprint deduplication and CSC union.
  Its `statistics_bytes` is just the small statistics tuple, not all metadata.
- `pattern_builder_scaling.jl` executes the complete, unchanged production
  `_brm_spl_pattern!` method in a minimal input container. It counts input cell
  storage and all retained index metadata, including linear `tptr`/`tz`/`rloc`,
  diagonals, prior maps and components. The source hash identifies the measured
  implementation. Repeated footprints test duplicate suppression; overlapping
  distinct footprints test retained structure separately from pair visits.
- `width_scaling.jl` calls the public planner on ordinary Gaussian cells using
  `dot` to preserve a genuinely coupled footprint. It passes no AD backend,
  sets the bound to 32, and asserts that all effects are sampled with no prepared
  conditional problem. This measures structural planning and generated query
  setup, not just the selection helper.

Complete production builder results (bytes, rounded to decimal MB):

| Shape | Width | Cells | Pair visits | Retained nnz | Allocated MB | Index metadata MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| repeated | 32 | 100 | 1,024 | 1,024 | 0.541 | 0.029 |
| repeated | 32 | 400 | 1,024 | 1,024 | 2.072 | 0.110 |
| repeated | 128 | 100 | 16,384 | 16,384 | 2.701 | 0.108 |
| repeated | 128 | 400 | 16,384 | 16,384 | 7.440 | 0.420 |
| overlapping | 32 | 400 | 409,600 | 26,161 | 5.221 | 0.120 |
| overlapping | 128 | 400 | 6,553,600 | 118,129 | 18.019 | 0.429 |

Every point retains zero per-cell quadratic pair-map entries. Width 128 with
400 repeated cells keeps 51,200 input incidences, a 263,336-byte CSC pattern
and a 1,122,952-byte complete fixture. Distinct overlapping blocks still visit
their required local pairs; those visits are not stored as duplicate triplets.
With a fixed local width bound, their work is bounded by that width times
footprint incidence. Storage follows input incidence and the retained sparse
pattern, including its diagonals and prior edges.

Public planning allocated 18.20/23.02 MB at width 64 with 100/400 cells, and
21.95/37.28 MB at width 256. All four plans retained zero integrated coordinates
and 66/258 sampled coordinates respectively; none prepared conditional AD.
Their isolated process peaks were 1.01–1.08 GB including compilation, while
the warmed planner took 0.033–0.046 seconds. The raw TSV retains each result
and its source hash.

To reproduce, run each parameter tuple in a fresh process inside the usual
compute-token wrapper (and use `JULIA_PKG_OFFLINE=true` when dependencies are
already present):

```sh
/usr/bin/time -v julia --project=test research/sparse_laplace_factors/pattern_builder_scaling.jl 128 400 repeated
/usr/bin/time -v julia --project=test research/sparse_laplace_factors/width_scaling.jl 256 400
```

The builder and microprobe matrix is `(width,cells,shape)` =
`(32,100,repeated)`, `(32,400,repeated)`, `(128,100,repeated)`,
`(128,400,repeated)`, `(32,400,overlap)`, `(128,400,overlap)`.
The public-planner matrix is widths `(64,256)` crossed with cells `(100,400)`.

These bounded fixtures do not establish full Atlas runtime, memory or fitting
speed. Sparse factorization can still incur fill-in, sampled targets can be
large, and raising `max_cell_width` permits genuinely dense local blocks.

### Connected SVI separators and weighted continuation

- `julia --startup-file=no test/nlme_svi_separators.jl`: bounded deterministic
  hub/chain policy, explicit overrides and atomic promotion budgets.
- `julia --project=test test/nlme_svi_separator_native.jl`: actual hub/chain
  repartition, full-density/native Reverse-gradient equality at nonzero points,
  automatic work sampling, optimizer continuation and structured streaming carry.
  A prepared model reuses its SVI target only under the same separator policy and
  budgets, a resume finds it again, and snapshots name the inference units.
- `julia --project=test test/nlme_svi_missing_entries.jl`: missing `mi(x)` entries in
  `brm_svi_combine` and in later windows. Unit factors are set by hand and no
  iteration runs, so each entry's start shows which observation it came from.
  Slices match an entry by its unit and place, a table's entries by the table. In a
  window on other data unit draws start fresh, and centered or shared entries are
  refused; checkpoints of an earlier version in both uses.
- `julia --project=test test/nlme_svi_pending_centering.jl`: units whose checkpoint
  was saved before learned centering switched on. Which controls wait, a window
  without iterations, new and learned units before the switch, the switch and the
  learning after it, units that return after an absence or a window without any of
  them, and exact resume before and after the switch. First-order gradients only.
- `julia --project=test --threads=2 test/nlme_svi_weighted_resume.jl`: exact
  trajectories for uniform/work batches and dense/structured local factors,
  lazy polishing, thread-count changes and a fresh-process checkpoint resume.
- `julia --project=test test/nlme_svi_cell_units.jl`: pure `cell_units`
  ownership on a hand-built layout: which subjectless cells share a unit, what
  may join them, `:first_unit`'s old layout, and cost linear in the supports.
- `julia --project=test test/nlme_svi_cell_units_native.jl`: the same on
  `research/svi_cell_units/toy.jl`'s sensor model: unit terms sum to the full
  density and native gradient, separators, zero-dimensional units, fits,
  resume from `:first_unit` checkpoints, streaming windows, row-counted `work`
  and the refusal under `:subjects`. About 15-20 minutes on a busy host.
- `julia --project=test --threads=2 test/nlme_svi_field_units.jl`: a read-pair
  field's states in units' own factors (`field_states=:units`). Unit and global
  terms add up to the whole model in value and gradient (`check_whole_model`).
  The public fit resumes to the same trajectory and is the same at one or two
  tasks. A held target is reused only under the same `field_states`, a resume
  finds it again, and a `:units` snapshot loads without BRM. Under
  `LearnedCentering(; fields=true)` scalar and correlated centering gradients
  agree with the full RK posterior, a batch takes only the row derivatives its
  terms read, and a fixed-support streaming window carries the learned
  coordinates even when a station is absent. Without `fields=true` the states
  stay packed, in a fresh fit and across a window. A spatial field with no
  time axis passes the same whole-model and centering checks. Changed support,
  changed ownership and mesh fields are refused.
- `julia --project=test test/nlme_svi_field_covariance.jl` compares covariance
  of within-station changes under `LearnedCentering(; fields=true)` on two SVI
  seeds against four NUTS chains.
- `julia --project=test test/nlme_svi_field_rows.jl` reads one coefficient row
  of the field law through the reader SVI uses, checks its derivatives in the
  two lengths against central differences on fields of 256 and 4,096 states,
  and prints what the row and its Jacobian cost at each size.

### A unit's whole series under one law; units under a known population law

- `julia --project=test test/nlme_svi_series_law.jl`: each station's series is
  one observation under a consumer-written law, an exact Kalman filter's log
  likelihood bound as a leaf of a whole-event observation provider. The filter equals the dense Gaussian of the
  readings, the RK target's native Reverse gradient equals central differences,
  each pointwise term is its station's oracle, and `brm_svi_fit` with the
  stations as units (factors of three statics each) is compared with NUTS on
  the same target. One station under a known population law (known means by
  `offset(...)`, every SD and the correlation known) is one unit whose block
  packs no scale or correlation coordinate: its density equals an independent
  oracle, its SVI fit is compared with NUTS, and a partly known block holds its
  known margin's SD. Two chained windows carry each station's filter state as
  data. The NUTS references make it the longest part.
- `julia --project=<NLMEEstimation scratch env> test/nlme_partly_known_blocks.jl`:
  a subject block that holds some of its values known, on a linear Gaussian
  model. Known scales under a sampled correlation are one family holding those
  margins' SDs at 1 (`FixedOmega(sd = ...)`, a known margin's η its effect over its
  known SD); a known correlation is a family at the identity with its sampled
  scales in θ. It checks conditional likelihoods and empirical Bayes modes against
  closed forms, `check_protocol`, the embedded Laplace hook on the family that
  holds an SD (its value against NLMEEstimation's own Laplace, its gradient
  against central differences, its marginals' sum against the exact marginal),
  a packed point
  read back, the population prior
  against the named densities over the free coordinates (value, gradient and that
  it integrates to one), FOCE(I) at the exact objective's stationary point and
  SAEM near it, `brm_nlme_joint_start`, `brm_svi_fit` against NUTS next to a known
  shared block, and that another held value is the same program.
- `julia --project=<NLMEEstimation scratch env> test/nlme_known_blocks_fit.jl`:
  NLMEEstimation on a linear Gaussian model whose block is fully known. The
  block is one `fixed_omega` family at the identity, the start and
  `brm_nlme_estimates` name its known values, conditional likelihoods equal
  the Normal oracle at η, `check_protocol` passes, the empirical Bayes modes
  equal the closed-form conditional modes, and FOCE(I) and SAEM fit the
  population with the block held.

## Reusable model view

`julia --project=test test/model_view.jl` checks declaration roles, scalar/vector/
matrix/higher ranks, zero-length axes, callable documentation and all three
semantic projections. It verifies that viewing a model never evaluates a custom
helper. The descriptor fixture checks constrained simplex dimensions and keeps
logical quantities separate from generated carriers, without fitting or compiling
Stan. Set `BRM_MODEL_VIEW_HTML` to an output path to save a browser preview.
The model-view files share `model_view_plain_text_checks.jl`: titles and tab
labels must occupy real lines, source remains multiline, default-input rows are
readable fields, and renderer implementation dumps are absent. These checks cover
builders, bound declarations, reusable components, descriptors and prepared RK
views, retaining the helper/default non-evaluation guards.

`julia --project=test test/model_view_edge_cases.jl` covers joint and transformed
response roles, callable documentation inside mixture-component lists, optional
component defaults and explicit empty-input states. Helper/default functions must
not run during any projection.

`julia --project=test test/model_view_rk.jl` checks the RK extension with RKPPL
0.1.93 or later: constrained simplex dimensions versus free-coordinate counts,
ragged/empty cells, matrix parameters, custom helper documentation, existing-build
wrappers without lazy binding, and both ordinary and data-free replay boundaries.
It builds toy models but does not prepare a density query or fit them.

`julia --project=web-macro web-macro/validate_model_view_export.jl <new-output-dir>`
exports the same view as a Quarto PDF and a static HTML site. It verifies the
PDF link and the documentation content without executing the fixture's helper.
Run `kb-playwright-python web-macro/validate_model_view_browser.py <output-dir>`
for real browser acceptance of bundled highlighting, touch/keyboard tabs,
documentation disclosures and the PDF download in light and dark themes.
The browser script owns and closes its temporary server and Chrome process.
For fresh RK, descriptor and component captures, also run
`julia --project=<rk-env> web-macro/validate_model_view_prepared_export.jl <output-dir>`
after the main export, then append `--prepared` to the browser command.
The current dependency floor includes Julia-documentation projection and the
shared Julia doctest grammar. Both the base and prepared bundles must pass strict
export and browser checks; the base checks remain independently runnable.
The RK environment must contain BRM, HTMXObjects, ReactiveKernels and
ReactiveKernelsPPL. This explicitly prepares toy objects, then exports the
supplied objects with helper evaluation guarded off. Browser checks cover
ragged element shapes, constrained simplex carriers and optional input rows.
