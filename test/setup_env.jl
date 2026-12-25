# Rebuild the test environment.
#
#     julia --project=test test/setup_env.jl
#
# The test env pins external source dependencies plus the unregistered
# BRM root itself. Each pinned package is materialized at a specific GitHub
# COMMIT in this host's store (`test_package_store()`, outside the checkout);
# there is NO dependence on any shared `~/github/nsiccha/<pkg>` checkout. A
# full-SHA revision is branch-independent, so it does not matter that several of
# these live on a `dev`/`devibe` branch rather than `main`; the commit only has to
# be pushed to GitHub, except fleet revisions and unpublished review candidates,
# which are materialized from their host mirrors (`package_mirror`).
#
# The store is what lets a fresh worktree or job reuse compiled images: Julia
# rejects an image built from another source path, so a dependency under the
# checkout rebuilt with its whole reverse closure every time. Only BRM itself and
# its extensions rebuild now, whose source really is this checkout's. Develop the
# store's real path: an image built through a symlink in the checkout records that
# path and dies with the checkout. Its checkouts are read-only and never rewritten
# (a fresh mtime rejects an image too), and evicted after two unused weeks.
#
# Enzyme is the ecosystem's `dogfood` line (user pick on decision
# `BayesianRegressionModels/decisions/2026-10-28T15-34-11-008-0n0kgfh`): reviewed
# repairs no registered release carries, which BRM's RK cell gradients need. Its
# commits are materialized from the KB hosts' Enzyme mirror (`package_mirror`) when
# available, and it runs against its own libEnzyme build
# (`deps/dogfood_libenzyme.toml`). `apply_dogfood_libenzyme()` checks the host
# and Julia version and points `Enzyme_jll` at the matching build
# through the KB resolver's own step, and refuses where there is none: the
# stock library gives wrong Reverse gradients the build fixes (skill
# `enzyme-use`).
#
# ReactiveKernels contributes six developed paths from ONE pinned checkout: the
# monorepo root and the nested packages of `RK_NESTED_PACKAGES`, which have no
# standalone repos.
# `ReactiveKernelsPPL` has its own repository and its own pin.
#
# All developed paths enter ONE `Pkg.develop` call on EVERY Julia version we run.
# On 1.11+ the `[sources]` blocks in `test/Project.toml` (which mirror these
# revisions) would also resolve them; on **1.10, which is what this suite runs
# on, `[sources]` is IGNORED**, so a bare `Pkg.resolve()` fails with
#
#     ERROR: expected package `Treebars [e1e568c4]` to be registered
#
# an error that looks like a missing registry rather than a version-gated
# feature. This script is the version-independent answer.
#
# Bumping a pin is a deliberate one-line edit here (+ the matching `[sources]`
# rev in test/Project.toml), reviewed like any other change — not a silent
# consequence of whatever a shared checkout drifted to.
#
# It is idempotent — re-running it validates/reuses the exact cached checkouts —
# so it is safe to run before any suite when unsure of the env's state.
using Pkg, TOML

include("dependency_floors.jl")

const REPO = dirname(@__DIR__)
const TESTENV = @__DIR__

# name => (github url, pinned commit)   — comment records the branch the commit
# is on, for humans; the pin itself is the full SHA and needs no branch.
const PINS = [
    # DocStringExtensions 0.10 closure used by WarmupHMC; the Optimization
    # repository contributes only its two subpackages, not the umbrella.
    # SciMLBase is registered: 3.60 and later admit DocStringExtensions 0.10.
    ("DocStringExtensions", "https://github.com/JuliaDocs/DocStringExtensions.jl", "7c7eb4eb364c26c3dbca3df57a46272aa5742377"),
    # SciMLSensitivity in the RK example inventory needs LinearSolve 5;
    # this published repair admits the same DocStringExtensions 0.10 closure.
    ("LinearSolve", "https://github.com/nsiccha/LinearSolve.jl.git", "2b9a4378fecb5a7a938aba88b4e0f40a75b0781c"),
    ("SciMLOperators", "https://github.com/SciML/SciMLOperators.jl", "1059c2d049d0270c8ca8283b3375fd01ec0a64c3"),
    ("SparseConnectivityTracer", "https://github.com/JuliaDiff/SparseConnectivityTracer.jl", "5470bb186f9ea73efa2807a9fafd11b866d832f8"),
    ("Optimization", "https://github.com/nsiccha/Optimization.jl", "20b0bb15f3f6b6a82eb4395bc8dc80deab67d4f2"),
    ("ReparametrizableDistributions", "https://github.com/nsiccha/ReparametrizableDistributions.jl.git", "8d58a9337328cc8c9bf2508c039c132cfa3535ed"),  # 0.4.0: JAX and C++ source for the log-space Dirichlet simplex with one concentration per component (0.3.6; 0.3.5's C++ is broken)
    ("PowerScaling", "https://github.com/nsiccha/PowerScaling.jl.git", "f86504dee4c472511035c5ba25811bd02fc50a47"),  # 0.1.3: stable CJS distances, centered log weights and a stricter reliability check for small samples
    ("HTMX", "https://github.com/nsiccha/HTMX.jl.git", "f8c2376e18e3aeab72ff20418652a1bc7a0c91e9"), # 1.4.7, dev
    ("HTMXObjects", "https://github.com/nsiccha/HTMXObjects.jl.git", "5dd6bf59efd241883d90f6d01bcc2c04842de01e"), # 0.1.311, devibe
    ("DynamicObjects", "https://github.com/nsiccha/DynamicObjects.jl.git", "b40fbb507691843445e5b8000b9e036f0739576b"), # 0.5.75, pre-inference
    ("TreeArrays", "https://github.com/nsiccha/TreeArrays.jl.git", "e474d649249ab851ffef3e3aeff70f8f7d24533a"),
    ("AlgebraOfVega", "https://github.com/nsiccha/AlgebraOfVega.jl.git", "a61bae86c4c13b4afd97026898443af7bf261078"),
    # Public dogfood retains pivoted KLU inversion and its checked boundaries;
    # registered 0.2.2 does not carry these repairs.
    ("SelectedInversion", "https://github.com/nsiccha/SelectedInversion.jl.git", "664f4324a406be5a6bc2c559547e8ac9219f69ff"),
    # Current KLU solver and locking, with eager/lazy SuiteSparse initialization
    # repaired for Julia 1.10 as well as current stable Julia.
    ("KLU", "https://github.com/nsiccha/KLU.jl.git", "e97a101932d2ab172289f9d6f25814cb5ef84a22"),
    # One-sided LogNormal moments and tail-stable truncation mass, plus the
    # public support correction: reject invalid DirichletMultinomial
    # counts/totals before gamma evaluation. An RK/RKPPL version floor alone
    # cannot select this Distributions revision (snag dirichlet-multin-457e95cf).
    ("Distributions",     "https://github.com/nsiccha/Distributions.jl.git",     "7beed552589bfb593038b1055827724695c3b492"),  # dogfood, retains the moments and support repairs
    # Select both maintained dependencies explicitly on Julia 1.10.
    ("SpecialFunctions", "https://github.com/nsiccha/SpecialFunctions.jl.git", "51941d72276a8838a56c43b2cbe07df9faa1c6d4"),
    ("StatsFuns", "https://github.com/nsiccha/StatsFuns.jl.git", "12e056b8a3c84f77bd773361f986d5dad3dcc1ab"),
    # 359a4fae (StanBlocks 0.2.8) adds the native explicit-total
    # Dirichlet-multinomial density, pointwise likelihood and predictive RNG.
    # StanBlocks 0.2.10 preserves infinite bound data through BridgeStan JSON.
    # 0.2.12 registers stable hypot, including Base.hypot function values.
    # 0.2.14 adds stable lower-truncated LogNormal moments and log-CDF tails.
    # 0.2.18 implements segment in @juliacompat for the native GMRF density.
    # 0.2.19 lowers indexed /= in the same native sparse solve and prior RNG.
    # 0.2.20 supports explicit local declarations shadowing outer cell inputs.
    # 0.2.21 predicts upper-only interval observations with the response omitted.
    # 0.2.24 predicts censored responses bound by the omitted response itself.
    # StanBlocks 0.2.25 preserves component-call keyword labels inside plates.
    # StanBlocks 0.2.26 preserves EachCol/EachRow at ordinary helper boundaries.
    # StanBlocks 0.2.30 (904e839a) makes a number passed to `stan_call` a data
    # literal, so `brm_von_mises`'s argument-dependent `autokwargs` support
    # `[mu - pi, mu + pi]` has a qualifier `stan_descriptor` reads (snag
    # autokwargs-suppo-412811f6).
    # StanBlocks 0.2.31 collects tuple-valued plate cells as array[N] tuple(...),
    # so a component called in a cell may return named values (b28164c).
    # 0.2.38 adds differentiable algebraic roots for the seal support bounds.
    # 0.2.40 evaluates data-only algebraic bounds in native descriptors.
    # 0.2.53 retains the per-member indices of a grouped smooth across Stan blocks.
    # 0.2.57 keeps a plate cell's tuple with a per-cell-length component as a Stan
    # loop local, so a record component's named return may hold a per-member
    # vector (c83e3c4e, on devibe as merge c0df90a9; snag record-component-232b0853).
    # StanBlocks 0.2.63 reports both endpoint and subject boundaries for nested plate outputs.
    # StanBlocks 0.2.69 keeps inline comprehension locals inside a plate
    # deterministic, without allocating phantom parameters (subject gathering).
    # StanBlocks 0.2.71 draws a scalar `binomial_logit` observation, which a plate
    # cell's `Binomial(n[i], logistic(eta))` lowers to (snag sbbrmi-on-a-brm-234397df).
    # StanBlocks 0.2.72 embeds a sub-model called through a `GlobalRef` head like its
    # name, which a caller-module SBBRMI body names BRM's submodels by (snag
    # StanBlocks globalref-submod-4e508e79).
    # StanBlocks 0.2.83 resolves a sampled parameter before its first use, so a
    # statement reads a later submodel's flattened parameter (`b_site_log_scale`
    # before `b_site ~ ranef_intercept(...)`), which the joint `condition_groups`
    # draw of a redrawn grouping reads (snag slic-statement-c-e15bc0bd).
    # StanBlocks 0.2.84 resolves a call head or a distribution HOF's family slot
    # to a callee, never to a parameter of the same name, so `dar`'s persistence
    # `beta` takes a `Beta` prior again (0.2.83 refused it as a cycle; snag
    # parameter-named-c73ee917).
    # StanBlocks 0.2.91 (9b2762bc) lets an observed `@scan` read back steps
    # that are vectors, `y[i][t] .~ Normal.(…)` over three-level data (snag
    # observed-scan-wi-31b56d0f; test/scan_vector_steps.jl).
    # StanBlocks 0.2.92 (01665df4) gives one `y_likelihood` term per observed
    # entry when a cell observes `y[i][1]` outside a scan (snag
    # pointwise-likeli-481f9d83; test/scan_vector_steps.jl).
    # StanBlocks 0.2.93 (373fc627) draws a scan's vector steps when the
    # response is omitted (snag observed-scan-wi-fdb54a0b;
    # test/scan_vector_steps.jl).
    # 0.2.96 types explicit/default keywords and integer-sized results in the
    # public return_type_of query used by matrix operand shape probes.
    # 0.2.97 (e50be23a) answers -Inf where Stan's samplers reject a proposal,
    # such as a positive scale whose `exp` overflows, given the BridgeStan
    # dogfood pin below (snag gamma-prior-targ-e39e35b8;
    # test/stan_rejection_scale_overflow.jl).
    # 0.2.98 (0f4dd3e5) makes a data-seeded deterministic `@scan` whose steps
    # read a parameter a transformed parameter, and traces scalar `min`/`max`
    # with a real operand as `fmin`/`fmax` (snag deterministic-sc-bcbb5d7f).
    # 0.2.100 (7298bc97) accepts a value conditional `c ? a : b` in a model
    # body, such as a scan step (snag scan-step-local-f116f0d2;
    # test/scan_deterministic.jl).
    # 0.2.102 (e8750dd2) evaluates a data-only size written `c ? a : b`, such
    # as `convolve_delays`' `vector[D > 0 ? D : A + B - 1]` (snag
    # stan-descriptor-031aa848; examples/EpiRenewal/test/runtests.jl).
    # 0.2.105 lets an `@deffun` keyword hold a function beside other keywords
    # (snag function-valued-3d11a3cb), and 0.2.108 (47bbd989) lets a closure
    # capture a name the function it is passed to also uses (snag
    # closure-capture-cc03b368; both examples/EpiRenewal/test/runtests.jl).
    # 0.2.110 (b7a666ee) offers no `:fit` on a program with a `maybecv` mark,
    # so a `held_out=` model or a forecast is for prediction given a fit (snag
    # stanblocks-use-3-5eb79cd7; test/prior_predictive.jl).
    # 0.2.112 checks derived data dependencies when rebinding a SlicModel or StanModel.
    ("StanBlocks",        "https://github.com/nsiccha/StanBlocks.jl.git",        "c997aa5e879554ac0f606614db5f970e9d403037"),  # devibe: `restricted(family, args...; lower, upper)` declares the bounds and keeps the plain kernel (566bbc0f, StanBlocks 0.2.7, snag in-slic-declare-996328e0), which SBBRMI emits for every prior bound; a `truncated` draw succeeds whatever mass its window holds: after 100 misses it inverts the base CDF on the window (9a4fb3a6, StanBlocks 0.2.6, snag truncated-rng-re-bd555cae), which BRM's omitted truncated responses and `_gen` draws call; `rv[idx]` selects groups of a ragged value and `sum(rv)` adds its groups elementwise (ffbaff09, StanBlocks 0.2.2, snag selecting-severa-027a8191), which BRM's model-scope reads of a ragged plate output pass through; Stan's `sum_to_zero_constrain`/`_unconstrain`/`_jacobian` trace (8e57a83, snag sum-to-zero-cons-90a72024) and `head`/`tail`/`reverse` (359844e, snag stan-vector-buil-5792b9e5), which `T::shares(total)` cell latents call, both in f5e4650; a `Vector{Matrix}` data value ingests as a `RaggedMatrix` and `X[g]` reads the g-th matrix in a plate cell (c9504e99, snag ragged-matrix-da-163255e9); a plate cell may bind a matrix local of fixed or per-cell size (a57951eb, snag binding-a-per-ce-e16efa8d); a plate's Stan names follow from each value's own name, without the `__pl_mem_1` suffix (1d93a65), and `stan_interface` / `stan_data_json` describe the program (dc3f713), both in fd91d0c; tuple descriptor entries carry their components in `fields` (785edf4); ragged sizes are reported derived (9118764); a values-free `maybecv(:y)` marks an observation with no values as predicted given a fit (c4671eb, snag held-out-observa-58a2eb13); shared scan arguments read once per step, linear in series length (b97fc5a6); Stan's vectorised builtins (`fmax`, `fmin`, …) evaluate elementwise in the Julia layer, so a per-axis `fmax(0.0, lo)` bound reads one value per coordinate (c7293b88); descriptor inputs/outputs carry `constraint_values`, their bounds evaluated against the bound data (b233afbc); a `ValueFamily` as the base family of `weighted`/`truncated`/`censored`/`interval_censored` with `lcdf=`/`lccdf=` companions (94e414bb); descriptor outputs carry their value shape as `dims`; non-finite literals render as Stan infinity builtins; `weighted` over censored/truncated/interval_censored; an exchangeable ordered prior re-draws as the sorted iid draw; observed scans and per-cell scan lengths (82a954da), also through a do-cell parameter that shadows its data name (4ee6e0e8); integer step locals in nested scans (2f5b6203); a latent or observed `@scan` inside a called `@slic` submodel (e67bc314), observing a plate cell's group (d3483f11); `interval_censored`'s interval by keyword and unknown combinator keywords refused (897557c); typed `=` in `stan_descriptor` (204e5a7)
    # Cooperative interruption used by BRM's progress hooks.
    # Treebars 0.1.5 satisfies the pinned ReactiveKernelsPPL extension floor.
    # Treebars 0.1.5: nested progress used by recoverable adaptive SMC pilots.
    # Treebars 0.1.7: DynamicObjects 0.5.21 (required by HTMXObjects 0.1.135) requires Treebars 0.1.6.
    ("Treebars",          "https://github.com/nsiccha/Treebars.jl.git",          "36a242687ea8c7634c3d89431e7c5b2aba017191"),
    # 0.2.11: public covariance projection used by selective SMC carries.
    # 0.2.19 satisfies ReactiveKernelsPPL 0.1.168's SMC extension floor.
    # 0.3.0: accessors read earlier pairs at their model values, which BRM's
    # centering accessors require (todo 08c6jet).
    # 0.3.38: fixed model maps composed with native adaptive pairs/chains.
    # 0.3.39: ordered adaptive stages (rw pairs and the learned order before
    # the cdar level chains). 0.3.43: `scale_centering = true` on a problem
    # with a CandidateScoringPlan, and the public `centering_at` (snag
    # adaptive-centeri-7c452666). 0.3.46 / 0.3.47: whole-chain innovation
    # comparison for `MarkovChain` and `scale_centering = true` widening on
    # chains with the Enzyme guard on every Julia (snag
    # markovchain-leve-166430a8). 0.3.51 is the first version that admits
    # ReparametrizableDistributions 0.4. 0.3.53 takes SciMLBase from the
    # registry instead of our fork. 0.3.54: a poor centering also restarts a
    # window under a CandidateScoringPlan, which BRM problems have. Published
    # on WarmupHMC dev.
    ("WarmupHMC",         "https://github.com/nsiccha/WarmupHMC.jl.git",         "18c18c30035da7f3c4c91469a5be64cd904f72ae"),
    # Current Pathfinder dogfood retains bounded save_trace=false diagnostics.
    ("Pathfinder", "https://github.com/nsiccha/Pathfinder.jl.git", "2bca4aa6468290fb0e542da41faccc9f3039c46f"),
    # RecipesBase 1.4 lives in this monorepo. Its public dogfood revision
    # retains Julia 1.10 support; only the RecipesBase subdirectory is developed.
    ("Plots", "https://github.com/nsiccha/Plots.jl.git", "27d626b6ee13fc89bac5a318dba45071931c311f"),
    # Current PrecompileTools with the maintained Julia 1.10 compiler path.
    ("PrecompileTools", "https://github.com/nsiccha/PrecompileTools.jl.git", "e1198b45970f68eb507df5088696ce49684c7eff"),
    ("SequentialMonteCarlo", "https://github.com/awllee/SequentialMonteCarlo.jl.git", "d3a322394c7a1df07e3b5e941acc2960f4daf656"),
    # Current plain-function/array PPL surface, with data-only declaration inputs
    # retained before predictor inlining (computed membership axes; 606d76d0),
    # plus published live matrices (1t1v8zo) and callable array cells (0mr4zu5).
    # Contains db4f16aa (lower Cholesky + graph allocation + native callback AD
    # repairs), e0930dcd (a declared-array element is a scalar location summand),
    # 712c227b (vector-of-vectors nested-plate observations), 9e425eda
    # (LogDensity laws, link families, per-index arithmetic and derived responses
    # in nested plate cells), 628769da + ea596e50 (built graphs carry no bound
    # row count, so a graph built on one data set evaluates another), 683b8342
    # (one source always lowers to one program) and ed87ceef (a proven scalar
    # response location stays scalar; 0f7d2521 gives other locations their rows
    # once, without a ones vector). 83707d4d adds closure captures in plate
    # cells and scan steps (an enclosing name a do-block reads is shared whole,
    # never zipped), which BRM's emitted do-blocks use instead of Ref operands;
    # bed5d467 deprecates those Ref operands, and ecf99453 packs every hidden
    # bound operand (captures included) into one prepared-AD context, clear
    # of the 32-argument gradient cliff. 1603d87a adds
    # `prepare_sampler(...; retain=(:pointwise,))` and
    # `sampler_value_gradient_and_retained!` (pointwise densities from the
    # gradient's reverse sweep), which BRM's lockstep NLME gradient uses; it
    # contains ecf99453 and bed5d467, plus 3fc1f0c7, 54d4a7b9 and 46d5520c.
    # 5c2b80d5 keeps authored predictor names; 281933141 admits positional
    # level axes over pool definitions (`gg = vcat(g, h)`). f67bd182 adds
    # prepared HVPs, observation queries and pushforwards for Gaussian NLME.
    # 659a6e8b adds joint matrix columns and two-axis priors; cb3a0db7 reads
    # those columns in place during native reverse.
    # 7eafe9ba reads a positional level source as a whole pool, so per-group
    # tables need not have observation length. fbd0aef0 runs authored
    # `@plate for` cells over arrays per index; 2503ede6 supports undotted
    # per-index arithmetic. d702209e evaluates shared live cell outputs once
    # per subject and keeps weights based only on data independent of live
    # parameters. ddb68802 reports Gaussian observation arguments and colored
    # pushforwards for one observed array per plate index. fa23fe7f reads
    # columns of a row-gathered joint monotonic output in place during native
    # reverse.
    # 609c7a9d composes authored plate cells; a2268e47 adds compact
    # selected-coordinate cell gradients used by BRM's NLME adapter.
    # 68a77b03 binds a design without its conditioned response values to the
    # same program (snag rkppl-bind-a-des-e6cfca75), which `reprocess` uses
    # for prediction-only designs; dad59972 extends that to censored,
    # truncated and interval-censored responses (snag
    # rkppl-absent-cen-9af487f3). Both contain f13e68d4 (location-alias
    # elision renames cell parameters). ae731d3f + fe85d9f6 keep a location
    # over a computed design queryable by its authored name, e.g. `mu` over a
    # completed `mi` covariate (snag rkppl-location-a-2ec8954d); cc50dae0 is
    # the RK main containing them. It also observes a carried array that is
    # bound data in `@scan`, at top level and per plate cell (3581f5a8, snag
    # observed-scan-rk-f3f85355), and contains 60ff95f1 (sampled seeds and
    # steps in plate-cell scans). 6c7e18af adds a `@scan` in a per-cell
    # `@rkppl` submodel (c4008d62, snag per-cell-submode-cd87e071), and
    # contains ce48fc77 (`rk_ode_rk45_tol`), 9bef9c04 (per-row provider-law
    # subject cells) and fef26022 (queries skip unread plate outputs).
    # d92d6677 adds ac01d1f1d (`prepare_predictive`) and 2512d6b1c
    # (`predictive_node` / `predictive_targets` for a caller's own vectorized
    # cut), which test/rk_predictive.jl reads through `rk_bound_plan`.
    # 9af9b197 adds 276428589 (kernel construction for another package's
    # module inside a downstream package image, so a whole `RKBRMI` builds
    # in a precompile workload; snag rkppl-build-kern-4607ff90), and contains
    # a89e08381 (the `bind_data` structural cache) and 74e415976 (a computed
    # partition drives a per-cell loop). de89298a adds 7ba63ea6e
    # (`frozen_values`, `bind_data(…; frozen)`, `lower_rkppl(…; frozen)`: a
    # design binds its data-only definitions frozen by value, which
    # test/rk_fitted_state.jl replays without the training data) and
    # 28f8896d8 (a frozen design may omit an input of strings); snag
    # rkppl-bind-froze-da223711. 9f5d1e7de adds 6027d63bd (a position-batched
    # reader keeps each plate cell's result and the `reduce(vcat, cells)`
    # flatten in lane slots; snag position-batched-cc11130b). fd92ced46 adds
    # 207b0e056 (the slot survives a branch on `eltype(cells) <: Number`, the
    # form of BRM's emitted cell flatten; snag type-constant-la-902b10ce).
    # 356142a62 adds `jax_source` (666bb505f) with its host-side
    # `prepare_data` (888bdfd42; RK todo 0rouf39), which test/rk_jax.jl
    # translates RKBRMI backends through. 911df2b96 adds 39185dd24 (a call
    # on static operands, such as the GP jitter/period guards over caller
    # literals, is decided while JAX traces; snag jax-source-liter-a9e6219e).
    # 38265d407 adds 711b2034d (`reshape` with a `Colon` dimension, e.g. the
    # GP pair locations, translates; snag jax-source-resha-959acdfb).
    # 1d5b163fe adds 65bdd443f (a gather by a model-level index reads the
    # gathered value whole, so a model-scope `vcat` of the values `car` terms
    # return lowers; snag lower-a-brm-emit-2136dcc0), and contains 26d24ab55
    # (a `@plate` cell observes one vector jointly with `MvNormal`),
    # 965564845 (a dotted cell latent holds one value per element) and
    # a987c279a (LogExpFunctions 1.0.2 admitted; streamed `logsumexp` keeps
    # tie derivatives). 6ab16f510 adds cf9dde7ca (`prepare_ad_third`,
    # third-order contractions D³f[v, v, ·] for the per-unit Laplace
    # gradient; snag prepared-third-o-1e44dcc9). 8d29971f2 adds d5b22ec53 (a
    # native matrix product with a non-strided operand, such as a compact
    # cell's row of a correlated group block, runs an owned loop instead of
    # LinearAlgebra's tiled generic `mul!`, so each compact-cell gradient of
    # brm_svi_fit allocates ~2.8 KB instead of ~89 KB; snag
    # compact-cell-gra-ebf0a114). 0470e9e13 contains 8d29971f2 and adds
    # fe5c508c2 (a `@plate` cell latent's law reads a model value at the
    # index, `m[i]`; snag rkppl-cell-laten-b18e668a). b5e4760fc contains
    # 0470e9e13 and adds ae5aca6ba (prepared pullbacks and pushforwards over
    # several WANT ports in one sweep, which the structured Laplace's
    # non-affine fallback takes; snag ad-pullback-push-6f576925). bf8040f16
    # contains b5e4760fc and adds 6316fe45d (that pullback over several ports
    # differentiates under plain Enzyme Reverse when the ports read constant
    # design matrices; snag several-port-pul-e6344d44). 1c14fc131 contains
    # bf8040f16 and adds 0e96da576 (one joint `@plate` cell latent per index
    # with a caller-owned geometry, which `T::shares(total)` emits; snag
    # rkppl-per-index-5e9df9fe). e32d442c6 contains 1c14fc131 and adds
    # d35aee6cd (ReactiveKernels 0.1.2, ReactiveKernelsPPL 0.1.1: a `@plate`
    # output whose cells hold vectors is one vector per cell, so model-scope
    # `sum(cnt)`, `sum(cnt[k])` and `cnt[g]` read it; snag
    # summing-a-plate-eba2648d). b31d672fa contains e32d442c6 and is
    # ReactiveKernels 0.1.6: a plate cell computes a value it reads at several
    # rows (an `hcat` design, a column read, a level block) at those rows only
    # (snag compact-cell-sam-d85d96ae), which BRM's nested-NLME totals cells
    # need. 2a6829265 contains b31d672fa and is ReactiveKernels 0.1.7 /
    # ReactiveKernelsPPL 0.1.3: a location summand computed from `logistic`
    # binds (snag rkppl-leaf-colum-59c22941), as RKBRMI emits it from 0.2.45.
    # 06f92402a contains 2a6829265 and is ReactiveKernels 0.1.11 /
    # ReactiveKernelsPPL 0.1.12: a plate column reading a composed predictor
    # is one value, not a composition (e33632cc4, snag
    # rkppl-plate-colu-99114109), so a totals plate over a predictor offset by
    # another's gather lowers as RKBRMI emits it from 0.2.47. 3deb61ae0 contains
    # 06f92402a and is ReactiveKernels 0.1.12 / ReactiveKernelsPPL 0.1.14: a
    # compact cell reads its selected coordinates in constant time (c384a3f3e,
    # snag compact-cell-cal-58569833), and the compact cell gradient of a
    # three-margin `(1 | pk | subject)` block no longer raises Enzyme's
    # EnzymeRuntimeException there. 4f7ef46a4 contains 3deb61ae0 and is
    # ReactiveKernels 0.1.13 / ReactiveKernelsPPL 0.1.15: an array `@plate`
    # cell looks a label up on a `levels(g)` axis when `g` is a data-only
    # definition (06679067f, snag rkppl-submodel-l-00ff0f27), so RKBRMI's
    # stratified `gr(g, by = b)` block reads a grouping gathered from a level
    # table (`test/level_table_groupings.jl`). 452071f1b contains 4f7ef46a4
    # and is ReactiveKernelsPPL 0.1.16: a query preparation checks its binding
    # against a build once and a cell query reads its plate from the build
    # (1672820fb, RK snag brm-s-nlme-cell-d70abd20), so BRM's cell queries and
    # compact cell samplers no longer regenerate the whole program each (about
    # 45 s apiece on ArbeitsplatzAtlas's model). 8009f3a95 contains 452071f1b
    # and is ReactiveKernels 0.1.16 / ReactiveKernelsPPL 0.1.18: a cell query
    # computes `vcat` operands, typed response-location aliases, a source
    # gathered by several index vectors and group totals through an index
    # array at the cell's rows, each value once (RK snag
    # on-arbeitsplatza-6065a1ef), which the local `car_units` fields, grouped
    # shares and completions RKBRMI emits from 0.2.74 rely on for cells that
    # cost their own rows. 5e288b439 contains 8009f3a95 and is ReactiveKernels
    # 0.1.18: a number a cell computes that two of its values read at rows
    # evaluates instead of raising `MethodError` in `_cell_take_rows` (RK snag
    # cell-take-rows-s-e48675d0; ArbeitsplatzAtlas's `beschaeftigte_eg_kg`
    # cells). 51c8a1c4a contains 5e288b439 and is ReactiveKernels 0.1.21: a cell
    # computes `view(A, :, k)`, RKPPL's lowering of a column read `A[:, k]`, at
    # its rows, so the columns of a joint population effect (`pop[:, j]`) and
    # their design are computed at the rows a cell reads (RK snag
    # column-read-lowe-24508269). 0d3f92345 contains 51c8a1c4a and is
    # ReactiveKernels 0.1.22: a cell computes a value two statements of one
    # `@plate for` read (each a plate of its own), and a dotted value reading an
    # untyped numeric array at literal positions, at its rows (RK snag
    # form-value-compu-c1e0965c). a959bef75 contains 0d3f92345 and brings
    # ReactiveKernelsPPL 0.1.22: one cell's Hessian block and third-order
    # products over a compact selection (`prepare_compact_cell_ad` with
    # `prepare_ad_hvp` / `prepare_ad_third`, RK snag build-brm-s-spar-454be53f),
    # which the sparse Laplace's `@plate` cells read. It is ReactiveKernels
    # 0.1.25 (it contains 0d5fb817c): a cell of one value of a shared `@plate
    # for` cell computes nothing only its sibling values read (RK snag
    # sibling-only-pla-2b3df69e), BRM's compat floor from 0.2.85.
    # 5f18f4b84 (ReactiveKernels 0.1.29, ReactiveKernelsPPL 0.1.23) fixes
    # plate buffer inference from older compiled worlds, including the
    # nested SAEM population gradient (RK snag brm-canonical-44-a1653c2a).
    # 9c9434a2 (RK 0.1.32 / PPL 0.1.26) adds public sum-factor values,
    # structural footprints and compact higher derivatives for sparse cells.
    # 30d676c9 (RK 0.1.34 / PPL 0.1.28) preserves vector-valued outer
    # exemplars for a single sum, including empty reductions and selections.
    # 260d9a94 (RK 0.1.35 / RKPPL 0.1.29) preserves shape facts across
    # visible grouped kernels, so strict NLME cells read their owning group.
    # 4925e53d (RK 0.1.36 / RKPPL 0.1.30) includes homogeneous
    # empty/nonempty partition plans and scheduled-loop resets.
    # f851e008 (RK 0.1.37 / RKPPL 0.1.31) also binds data-computed entry
    # axes before shape inference (RK snag prepare-a-strict-13a9e1b8).
    # 81363978 (RK 0.1.38 / RKPPL 0.1.32) binds visible tuple-geometry
    # metadata operands before shape inference (prepare-one-resp-b1f58f91).
    # 23d26ca1 (RK 0.1.39 / RKPPL 0.1.33) keeps indexed direct predictor
    # reads beside reductions local (sum-factor-outer-ca5cc80e).
    # RKPPL 0.1.34: optional SMC adapter and data-only checkpoints.
    # 4df6564e (RK 0.1.40 / RKPPL 0.1.35) preserves natural scalar reads
    # of predictor elements in strict partitions, including separate row domains.
    # RKPPL 0.1.36: finite-state filtering, design rows and grouped scan outputs.
    # RKPPL 0.1.38 (RK 0.1.42): shared-prefix partition sampling and mixed
    # concrete partition-label plans.
    # 171f36b9 (RKPPL 0.1.39) keeps shapes through nested data-only helpers
    # inside sampled expressions, such as a bounded shares completion's
    # `lower=lo[x_shares_free]` (RK snag bounded-shares-g-792cef37);
    # dc06acc8 is the RK main containing it.
    # 8f7832e7 (RK main after 0.1.42 / RKPPL 0.1.39, no version change) bounds
    # partition-plan and metadata compilation at Atlas size: value-only shape
    # reads stay out of plans and bookkeeping helper calls stay separate
    # kernels (RK snag full-atlas-value-740085e1).
    # RKPPL 0.1.37: exact nonfinite SMC diagnostics across mutation tasks.
    # RKPPL 0.1.42 (RK 0.1.44): independent SMC pilot tuning, adaptive pilots and
    # portable correlated references.
    # RKPPL 0.1.47 (RK 0.1.47): the learned reference fits inflated pilot moments
    # (`reference_inflation`, default 2); stage summaries add coordinate and
    # reference SDs (snag learned-smc-refe-cc5677a1).
    # RK 0.1.50 / RKPPL 0.1.52: shared-prefix queries, packed gathered-column
    # shapes, strict row reductions and whole-row gathers,
    # unchanged scan captures, and censored ragged cell-factor projections.
    # RK 0.1.51 / PPL 0.1.53 keeps scalar plate collectors local through
    # helper calls, guarded captures and broadcast observation locations.
    # RKPPL 0.1.54 binds shared-prefix queries in the latest world and preserves
    # custom packed-vector storage and its local reads.
    # 5e9d2d03 contains 8b7caa90: guarded gathered sums retain reductions
    # through redundant typed aliases (RK 0.1.52 / RKPPL 0.1.55).
    # RKPPL 0.1.57: independent prepared-density SMC factories.
    # RK 0.1.57 / PPL 0.1.64: caller-owned joint density KernelSpecs and geometry.
    # RK 0.1.59 / PPL 0.1.66: property-based whole-parameter geometry dimensions.
    # PPL 0.1.60 / DistributionKernels 0.1.1 keeps Normal interval masses
    # and native Reverse gradients finite in both extreme tails.
    # Shared-prefix mixed derivatives, batched values and local supports
    # require RK 0.1.58 / PPL 0.1.65. RK 0.1.59 / PPL 0.1.66 also keeps
    # the broadcast domain through cached factor projection.
    # RK 0.1.61 / PPL 0.1.70: selective growing-window targets, conditional
    # recovery and bounded-rank joint Gaussian carries.
    # RK 0.1.62 preserves inner row selection through array-valued producer
    # plate cells, including BRM's shared correlated random-effect predictors.
    # RK 0.1.63 (57f9a59a; PPL 0.1.73) keeps the shared-prefix cut's frontier
    # types when preparing `partitioned` cell factors, so sparse Laplace
    # sum factors over shared model-scope helpers stay strict
    # (RK snag partitioned-cell-717ab7c7).
    # RKPPL 0.1.72 reports a vector simplex or ordered prior's own block
    # (plus sampled hyperparents) as its authored-factor support.
    # b5740888 (RKPPL 0.1.71) sizes a data-free replay from frozen whole
    # values, such as a gmrf support fitted from an indexed fit-role input.
    # fbf65b46 (RK 0.1.65 / RKPPL 0.1.74) deep-copies prepared queries whose
    # generated programs hold modules, as a Laplace plan over a gmrf does.
    # RK 0.1.66 / RKPPL 0.1.75 computes per-position helpers at a strict
    # cell's rows; f17b6a24 (RK 0.1.67 / RKPPL 0.1.76) also reads joint cell
    # latents and storage fields there. RK 0.1.70 / RKPPL 0.1.80 gives strict
    # cells row forms for matrix-row helpers, `vec` of a row value and whole
    # arrays read by index. 38421748 (RK 0.1.73 / RKPPL 0.1.82) also computes a
    # producer plate's cell and `b[p, 2]` of a computed matrix at their rows.
    # f17b6a24 (RK 0.1.67 / RKPPL 0.1.76) prepares strict observation-cell
    # footprints of a per-cell joint field and its named-tuple row reads.
    # 725059f4 (RKPPL 0.1.89): read-only constrained parameter shapes.
    # 0ee20c70 (RKPPL 0.1.93): authored local and reusable-definition docs.
    # Includes native row-dependent/shared mixture probabilities (0.1.90).
    # Also contains the adaptive pilot lifecycle introduced in RKPPL 0.1.91.
    # f8ab474a (RK 0.1.84 / PPL 0.1.97) preserves absent-observation
    # demand through scalar helpers and owned covariance blocks.
    # c1f175d7 (RK 0.1.84 / PPL 0.1.96): compact authored-query batches
    # share binding validation and exemplars; event inventory avoids full copies.
    # a9a7e9a2 (RKPPL 0.1.97): bound-data LKJ dimensions in reusable definitions.
    # Also contains RK 0.1.82 (b08cb894), which retains live broadcast fusion
    # after data binding, so batched vector-cell readers reuse their result
    # buffers at every position.
    # b0ffcdc1 (RKPPL 0.1.98, on RK main through 6ea1d4ca) normalizes
    # generated-module names in SMC checkpoint identities, so a fresh process
    # resumes an adaptive pilot of an RKBRMI model whose law is an emitted
    # binding (a gmrf field). df3eb8872 also fixes capture footprints through
    # row-computed index lanes in selective carried-window tuning
    # (test/smc_window_selective_api.jl; RK snag selective-carrie-1aa69e67).
    # db6bca825 (RK 0.1.86 / RKPPL 0.1.99) includes both fixes and the
    # follow-up scalar-observation gather-demand repair. Pin by SHA: these
    # versions also label earlier commits without the footprint repair.
    # cb3b33bd (RKPPL 0.1.100) adds opt-in independent adaptive grid pilots
    # (`tune_smc(...; grid_start=:independent)`) and the production worker
    # override `resume_smc(...; nthreads)`, which BRM forwards.
    # 7dced1e5 (RK 0.1.89 / RKPPL 0.1.102) keeps selected-unit gradients
    # and shared-row storage compact as unrelated units are added.
    # 28d70c34 (RK 0.1.94 / RKPPL 0.1.105) runs a tuple plate's statements only
    # at rows that read their entries, so automatic connected SVI units keep
    # their own coordinates. b9342dca (RK 0.1.96 / RKPPL 0.1.106) splits a
    # destructuring outside a plate around its data-only nodes, so a periodic
    # `hsgp`'s cell factors prepare with its settings read from data (RK snag
    # prepare-cell-fac-469bcafb). 79f0a7cb (RKPPL 0.1.107): a partitioned cell
    # whose shared prefix reads only some shared coordinates no longer throws a
    # BoundsError in `_refresh_cell_shared!` after its first call (RK snag
    # value-calls-of-p-b695f414). 7b53c65f (RK 0.1.104 / RKPPL 0.1.114) prepares
    # partition kernels from `u0`, so a response that reads a `@plate`-computed
    # vector whole (BRM's `flatten_cells`) partitions per cell unit (RK snag
    # whole-vector-res-64373f39). From RK 0.1.96 a compact cell's
    # `z_rows * transpose(tau .* L)` is strided and reaches BLAS `gemm!`, so its
    # Laplace HVP needs Enzyme 0cdbe188 below (RK snag brm-sorted-cell-e201f8d9).
    # 29711427 (RK main, RK 0.1.120 / RKPPL 0.1.128) reads a dotted `@plate` cell
    # latent's block through a bound table of ranges (cd58495a, RKPPL 0.1.126, RK
    # snag rkppl-dotted-pla-1629a747) and maps a typed view of it to its parent's
    # positions when the cell also reads a computed location (d6be1927, RKPPL
    # 0.1.127, RK snag dotted-cell-late-3789b8ea), so a cell's footprint is its own
    # block and `brm_svi_fit` gives the latent to its unit. A rule's data structure
    # reaches the rule `Const` in a planned body of 128 or more wrapped statements
    # (RK snag derivativerule-r-0d7e245c), which a gmrf field's prior needs once
    # such a latent's unit takes the authored-prior route. It also carries the
    # guarded-fill fix 78b564bd (RK 0.1.109) that `nlme_completion_laws.jl` needs,
    # and the RKPPL threshold-count and Dirichlet-length fixes 9b90eeac and d916b305.
    # ddc30859 (RK main, RK 0.1.130 / RKPPL 0.1.140) contains 29711427 and lands
    # ReactiveKernels:JAX's lowering (9cbe68ee): `jax_source` translates the CDF
    # laws and rule primals, a module is generic in sizes with `prepare_data(**raw)`
    # and `(unconstrained, **prepared)` signatures, and an observed `@scan` runs per
    # group, which `test/rk_jax_models.jl` requires. 88813eb3 (RK main, RK 0.1.132
    # / RKPPL 0.1.141) contains it and lands ReactiveKernels:JAX's pin 6
    # (6c8a9297): mixtures, multi-axis `hsgp` (integer `div`), a correlated
    # treatment dummy's host helper and `stack` of a host plate translate.
    # 51e6404f (RK main, RK 0.1.138 / RKPPL 0.1.142) contains it: `prepare_data`
    # writes an element of a list of arrays its source built in place and
    # translates only the taken arm of a decided type test (RK 0.1.136, snag
    # jax-host-nested-6a304948), and a gather through a ragged row keeps the
    # row's lengths, so reductions mask its padding (RK 0.1.138, snag
    # jax-ragged-index-b8420d16). `test/rk_jax.jl`'s grouped-read case, whose
    # row partition (`src/ragged_rows.jl`) is `prepare_data` host code, needs
    # both. 1701fb2e (RK main, RK 0.1.143 / RKPPL 0.1.145) contains it and
    # admits a density factor on a parameter-derived vector definition
    # (`d .~ Normal.(0, s)`, snag rkppl-vector-val-c101b992), which the
    # `rkppl_model(:car_icar)` / `(:car_bym2)` bodies' per-component soft
    # sum-to-zero needs (`test/rk_statistical_library.jl`). 298eaff0 (RK main,
    # RK 0.1.152 / RKPPL 0.1.150) contains it: `jax_source` takes a data-only
    # definition read by its fields from an untranslatable helper as a
    # `prepare_data` input (RK 0.1.151, snag jax-source-refus-8c6ed1ec), which
    # the car bodies' module needs, and a data-dependent `throw` becomes a
    # masked runtime check (RK 0.1.149). 4fa3b589 (RK main, RK 0.1.156 /
    # RKPPL 0.1.154) contains it: a selective window's fresh prior may read a
    # data-valued scale through BRM's named `<vector>_prior_scale` (snag
    # selective-fresh-96f7fe96), which research/filtering's fresh-unit
    # selective example needs. RK's and RKPPL's own `[sources]` are unchanged.
    # 95e62eab (RK 0.1.163 / RKPPL 0.1.155) preserves the row form of a
    # cell-local gather (snag cell-factor-ad-r-b4e2a0f4), which the nested
    # `@plate` sparse Laplace in `nlme_laplace_sparse.jl` needs.
    # 23fbef437 (RK 0.1.164 / RKPPL 0.1.156) also adds explicit SMC checkpoint rescore.
    # It includes RK 0.1.153's native LogNormal Reverse inference fix and
    # RK 0.1.161's allocation-free one-sided variance scan and plate folds.
    # 1c40ad337 (RK 0.1.198 / RKPPL 0.1.162) includes positional kernel calls,
    # captured group-label predicates and callable arguments in JAX host helpers.
    # 9f975f528 (RK 0.1.212 / RKPPL 0.1.168) binds a categorical response holding
    # only some of its stated classes (a replay's held-out class scoring).
    # d670c97b8 (RK 0.1.223 / RKPPL 0.1.172) reads categorical logits row by row,
    # K from the data (`CategoricalLogit.(eachrow(E))`, a concise class block), and
    # no longer exports `adaptive_centering_problem`, which is BRM's.
    # 93e326d2 (RK 0.1.224 / RKPPL 0.1.174 / DistributionKernels 0.1.10)
    # maps Categorical, Poisson, Binomial and Bernoulli to native density
    # objects, including HiddenMarkov's per-state emission graphs.
    # 0a9ca6bb (RK 0.1.231) preserves each tuple plate field's ragged lengths,
    # so retained vector outputs flatten into JAX constrain values.
    # d7a5033ae (RK 0.1.246 / RKPPL 0.1.187 / DistributionKernels 0.1.11): RKPPL
    # admits WarmupHMC 0.3 (`af0807c69`), which BRM's centering accessors need.
    # c373b090f (RK 0.1.251 / RKPPL 0.1.195) contains it: a failed ODE solve
    # throws `ReactiveKernels.ODESolveFailure`, which RKPPL's sampler targets
    # answer with -Inf (test/rk_ode_solve_failure.jl).
    # 4950e55bd (RK 0.1.261 / RKPPL 0.1.198 / DistributionKernels 0.1.12) keeps
    # ordinal interval, censored and truncated evidence finite in both tails,
    # with a JAX gradient for stopping-ratio evidence (RK snag
    # rkppl-ordinal-in-553ce5b3; test/ordinal_interval_evidence.jl).
    # 912fbdba8 (RK 0.1.262 / RKPPL 0.1.201) admits any vector the model
    # computes as `Ordinal` thresholds, a cell local per group included, and
    # translates `Statistics.mean` to JAX (RK snag rkppl-sampled-pe-bc377786;
    # test/ordinal_group_thresholds.jl).
    # 95d9b7a5a (RK 0.1.263 / RKPPL 0.1.203) gives the JAX module of
    # stopping-ratio ordinal evidence over cell-computed thresholds a
    # `jax.grad`: a counted `while` to a padded row length becomes a
    # `fori_loop` (RK snag jax-source-of-an-6bfaf24a;
    # test/ordinal_explicit_range.jl).
    # RK 0.1.289: fixed-domain HSGP JavaScript, including Julia Float64 error text.
    # RK 0.1.307 / 0.1.308: a fresh build of one model reuses the first build's
    # prepared sampler type (a const branch kernel inside a data-bound arm), and
    # branch_arms = "all" keeps side-by-side flag branches in one plate
    # (test/rk_rebuild_types.jl, snag rk-logdensity-pr-b8b1cc36).
    # RKPPL 0.1.244 reads one plate row over selected packed coordinates
    # (`indexed_value`), which SVI uses for a field state's conditional.
    # RKPPL 0.1.249 keeps shared data whole and identifies each joint cell latent’s packed block.
    # RKPPL 0.1.252 emits a joint cell's geometry and constrained rows in JAX.
    # RKPPL 0.1.255 binds indexed station densities with categorical labels.
    # RK 0.1.365 differentiates their constrained factors and exports the dense SVI updates.
    # RK 0.1.369 and RKPPL 0.1.256 read ragged matrix rows, runtime checks and loops per station.
    # RKPPL 0.1.258 keeps sums with parameter-dependent row checks in the outer likelihood.
    # RKPPL 0.1.259 preserves nested reading axes when a sibling response uses a fitted predictor.
    # RK 0.1.387 / RKPPL 0.1.262 retain fitted constructors for finite bounds and nested child kernels.
    # RKPPL 0.1.265 provides the joint parameter generator used by rk_prior_draws.
    # RKPPL 0.1.268 copies a bound plan for each WarmupHMC chain.
    # RKPPL 0.1.271 binds the cell rank of an omitted ragged response.
    # RKPPL 0.1.272 observes repeated-submodel arguments after a nested
    # deterministic plate (keyed readers of the parent's subject computation).
    # RK 0.1.410 / RKPPL 0.1.273 runs a scan step's work that reads only shared
    # values once per scan, so an `AR1Normal` cell's value allocates linearly
    # in its rows (test/ar1_normal_cost.jl; RK snag scan-step-re-eva-8952ed66).
    # RK 0.1.409 computes `1 - logistic(x)` as `exp(-log1pexp(x))` through
    # plate-output predictors, so a logit-mean BetaBinomial2 / Beta second
    # shape with a covariate stays finite past eta = 37 (RK snag
    # rk-stable-rewrit-f6a60366, BRM snag betabinomial2-af-14b00c0f). RK
    # 0.1.414 reaches an intercept-only (scalar) mean under both samplers and
    # a predictor adding a group effect gathered per row (RK snag
    # rk-0-1-409-logis-00ccd623); test/rkbrmi_logit_probability.jl checks it.
    # RK 0.1.429 (1492572ad) differentiates a non-allocating plate's
    # array-valued cells over slots of their own, so RKPPL's default
    # `nonallocating = :auto` gradient keeps the likelihood part of a matrix
    # parameter read in such a cell (RK snag nonallocating-pr-c4018422, BRM
    # snag rk-hmm-hierarchi-fb4e8abd); test/hidden_markov.jl's hierarchical
    # testset checks it.
    # RK 0.1.419 keeps a gather passed to a submodel at its rows through
    # `X * beta`, `vcat` and sparse products (RK snag cell-footprint-h-95e7b619),
    # and RKPPL 0.1.274 (RK 0.1.420) exposes an observed data-carried `@scan`'s
    # entries as one reduction with per-entry terms (RK snag
    # observed-scan-pl-df7dad18), so an `AR1Normal` cell's Laplace separates by
    # series and by step. 0d6395483 (RK 0.1.430, RKPPL 0.1.279) computes a
    # `vec(x)[rows[g]]` window's positions before gathering its entries once, so
    # such a per-entry term's third-order accumulator compiles in about a
    # minute instead of not finishing (RK snag per-entry-scan-t-01a68761).
    # 322a674fb (RK 0.1.433, RKPPL 0.1.280) reads `vec(reshape(v, dims...))` at
    # a cell's positions of `v` instead of whole rows of the reshaped matrix, so
    # each per-entry term of a scan over BRM's cdar state frame reads only its
    # own week's state (and the previous one at a week boundary) rather than
    # every week of its series (RK snag observed-scan-en-20041955);
    # test/ar1_normal_laplace.jl's growth bound checks it.
    # 322a674fb also carries what BRM's law blocks need. RK 0.1.426 / RKPPL 0.1.278
    # lets a scoped `merge` statement add a local to a submodel call (RK snag
    # rkppl-scoped-mer-ad54cf14), and RKPPL 0.1.277
    # takes a definition such as `g_fit_levels` as a slice declaration's axis
    # (snag rkppl-eachrow-sl-f66ade99): BRM's law blocks and their standard
    # overlay need both (test/rk_law_overlay.jl). RK 0.1.428 batches a HAVE
    # port by the name `prepare` accepted when a submodel returns a local
    # (RK snag vectorize-refuse-48a679df), which a law block's call is
    # (`level_inputs`, test/rk_new_population.jl), and RKPPL 0.1.280 lowers a
    # merged model with `frozen` and `cache` (RK snag
    # lower-rkppl-on-a-3649e4be), which a data-free replay and the lowering
    # cache of a law program need.
    # c749c6a5b (RK 0.1.436, RKPPL 0.1.281) contains 322a674fb. In a cell
    # factor it reads `length(x[I])` / `size(x[I])` of a gather by an integer
    # index array from `I`, so an `AR1Normal` per-entry term's scan bound
    # `length(t[rows[g]])` no longer gathers its whole series on every call
    # (RK snag per-entry-scan-t-6139072c).
    # 7977df6f8 (RKPPL 0.1.291) accepts explicit eachrow(hcat(...)) joint
    # draws with broadcast MvNormalCholesky constructors and a Ref factor,
    # and records every omitted outcome of such a row.
    # 0c799d557 (RK 0.1.455, RKPPL 0.1.297) contains 7977df6f8. `jax_source`
    # joins vectors of vectors row by row as Julia's `vcat` does (RK snag
    # jax-source-vcat-d25722ea), which the JAX module of a keyed collection
    # whose members return rows of different lengths needs
    # (test/rk_jax_models.jl, "keyed members of mixed shape").
    # d9f3be8b1 (RK 0.1.463, RKPPL 0.1.298) contains 0c799d557. `jax_source`
    # gathers by an integer index array of any rank (RK snag
    # jax-source-refus-1545eea9), which `rk_centering_cells`' factor shares
    # read (test/rk_centering_cells.jl).
    # 0e6e4840a (RK 0.1.474, RKPPL 0.1.302) keeps undotted elementwise array
    # arithmetic, including unary minus, local to a partition's selected rows
    # (test/nlme_svi.jl, "flat-row grouped observations").
    # 743c08b2e (RK 0.1.474, RKPPL 0.1.304) contains 215bf8e9c. A density
    # catalogue plate over an elementwise two-axis array prior (BRM's group
    # block `z[levels(g), 1:K]`) runs over the entries' column-major positions,
    # so a per-unit density-factor query no longer meets `plate_partition`'s
    # one-dimensional refusal (RK snag rkppl-plate-part-f3c55765;
    # test/nlme_svi_centering.jl, "an authored Gaussian vector the units own").
    # be14c5f98 (RK 0.1.481, RKPPL 0.1.313) contains 39d730182
    # (RKPPL 0.1.311): `jax_source` evaluates untranslated data-only
    # definitions from the current binding before selecting host definitions,
    # so a fresh binding exports opaque calibration values as module inputs
    # (RK snag jax-source-raise-32cad379; test/rk_jax_inputs.jl).
    # RKPPL 0.1.325 supports per-cell LKJ factors for correlated collections.
    # RK 0.1.504 batches nested member arrays; RKPPL 0.1.329 preserves public
    # per-cell HAVE cuts. RKPPL 0.1.332 also preserves explicit plate axes and
    # frozen nested input shapes when replay omits training arrays. The pin
    # includes MutatingFunctions 0.1.6 adoption and contains 889bf7315
    # (RK 0.1.515), whose gradients infer each slot's setup once.
    # RK 0.1.517 owns nested output arrays across reused cells, restoring
    # keyed-member density and gradient parity with a shared site margin
    # (test/component_keyed_readings.jl). RKPPL 0.1.335 names a broadcast
    # array prior's computed bound as its definition: a group scale's
    # `restricted.(D, max(0.0, lo), hi)` with data bounds lowers
    # (test/rk_studentt_scale_priors.jl). It contains 6c18c3d9f (RKPPL 0.1.334),
    # which routes an overlay's scoped `@plate` row edit into its owning
    # submodel, as BRM's stratified law overlay (law era 9) writes (RK snag
    # rkppl-stratified-c6ac425d). de76b1ce0 (RK 0.1.545, RKPPL
    # 0.1.347) binds an omitted response observed through a caller-owned law
    # in a dotted plate cell (`y[i] .~ LogDensity.(f, ...)`) as one array per
    # index, so `reprocess(fit, design)` and `rk_design_binder(fit)` accept a
    # design without it (RK snag rkppl-response-c-db276459;
    # test/rk_kernel_observation_families.jl). b9b4bb63d (RKPPL 0.1.348) is
    # RK main containing both. 56602aadb (RK 0.1.547, RKPPL 0.1.348) contains both
    # and translates host `unique` of a `Union{Missing,…}` column and
    # `nonmissingtype` in a JAX module's `prepare_data`, so an `mm(...)` block
    # with absent members codes its levels there (snag jax-host-unique-03e7e47b;
    # test/rk_jax.jl). 2e350fa83 (RK 0.1.552, RKPPL 0.1.351) contains d5f94d979
    # (RKPPL 0.1.350): a binding with real scalar data reuses a retained model's
    # construction, so a prior's data scalars keep one prepared query type
    # (snag rkppl-scalar-abs-b09ae6d0; test/runtime_numeric_settings.jl).
    # 4f23b536c (RK 0.1.553, RKPPL 0.1.354) gives an omitted response observed
    # in a plate over its own indices one cell per index of the values that
    # plate gathers, a caller-owned law's included (snag
    # rkppl-caller-law-f0096ff4; test/rk_kernel_observation_families.jl).
    # 0fbaddf0b (RK 0.1.553, RKPPL 0.1.356) checks a computed probability
    # vector shared by every row (`Ref([1 .- w, w])`) once, before the rows, so
    # a mixture component's row-invariant work runs once per evaluation (snag
    # rk-mixture-invar-9c758315; test/heterogeneous_mixtures.jl).
    # 45ce698b2 (RK 0.1.559, RKPPL 0.1.362) contains 45b2e58f0 (RKPPL
    # 0.1.358): a design that omits the response sizes it by the rows of a
    # matrix-product law argument, so `y .~ Normal.(X * b, s)` predicts on a
    # design without `y` (snag rkppl-absent-res-61909bf1;
    # test/matrix_vector_assignment.jl).
    # d0b534247 (RK 0.1.574, RKPPL 0.1.377) contains 73e7e1d88 (RKPPL
    # 0.1.377): every simplex samples Stan's coordinates, which BRM's
    # coordinate transport pairs by name (snag rkppl-simplex-co-e8d1963b;
    # test/rk_coordinate_transport.jl).
    # 47591a0f4 (RK 0.1.590, RKPPL 0.1.386) contains 9390d3487 (RKPPL
    # 0.1.386): discrete-latent memberships of censored, truncated,
    # interval-censored and weighted mixtures (snag discrete-latents-65a2747e;
    # test/rk_mixture_membership.jl).
    # 6d550dff0 (RK 0.1.593, RKPPL 0.1.389) contains 89321acf5: an observed
    # `@scan` inside a `@plate` cell may carry vector entries whose seeds and
    # steps are dotted, each margin observed under its own law (snag
    # rkppl-dotted-vec-b3dd4f99; test/scan_vector_steps.jl).
    # d6e42ccd0 (RK 0.1.601, RKPPL 0.1.391) contains 9270de134: a `@plate`
    # cell may observe one entry of its data outside a `@scan`,
    # `y[i][1] .~ Normal.(…)` (snag rkppl-plate-cell-d2ab1e85;
    # test/scan_vector_steps.jl).
    # b3792b7cb (RK 0.1.610, RKPPL 0.1.393, DistributionKernels 0.1.27) contains
    # e2f4379ee (RK 0.1.604: `jax_source` keeps static integers static through
    # dotted arithmetic such as `D = delay_max + 1`), ea2bab552 (RK 0.1.605:
    # `TraceableSource` keyword formals and `cpp_source` keyword calls), and
    # 229dfbb94 (RK law values in `@rkppl`: `LogNormal`, `Gamma`, `Weibull`
    # written as values lower to `KernelObjectValue`, snag
    # rkppl-keyword-di-acd8dcb2; test/censored_delays.jl, test/rk_jax_models.jl).
    # b3792b7cb contains 1164cf096 (RK 0.1.604, RKPPL 0.1.392): a lambda or `do` body
    # passed to a model call binds its own names (snag
    # rkppl-bind-data-d74c4966; examples/EpiRenewal/test/runtests.jl,
    # test/rk_callable_source_arity.jl).
    # 9ee76c642 (RK 0.1.613) adds `rk_logbesselix(nu, x)` in log space (native,
    # JAX and C++) so RKBRMI periodic and space-by-periodic HSGP graphs keep a
    # finite `d/drho` where `besselix` underflows (snag hsgp-periodic-sq-692127c8;
    # test/rk_periodic_hsgp_graph.jl, test/hsgp_space_periodic.jl,
    # test/rk_space_periodic_hsgp_jax.jl).
    # 82d2c1d contains RK 0.1.643 and DistributionKernels 0.1.28: compatible
    # endpoint constraints, checked singleton extraction, C++ bound-transform
    # math, and Real NB2 count support needed by family_by exports.
    # 6079e816 (RK 0.1.649) also exports the chained comparison used by
    # family_by prior support guards, preserving laziness and ordinary AD.
    # 39c2355c8 (RK 0.1.665) also emits one-operand `*` as its operand
    # (RK 0.1.659, a one-axis geometry's shape product) and `erfcx` for the
    # normal log-CDF tail (RK 0.1.665) in C++. It contains 86a9b699d (RK
    # 0.1.661), which runs deterministic `@scan` seeds in authored order, so a
    # seed may read another carried array's already-filled seed (snag
    # deterministic-sc-82bb6b74; test/scan_deterministic.jl).
    # RK 0.1.689 exports both numeric labels and nested walk rows.
    # RK 0.1.691 retains the original symbols of prepare_data inputs.
    # RK 0.1.698..0.1.704 (fbc66da9) add plate tuple destructuring, padded
    # matrix row gathers, ragged-row × fixed-col plate matmul, grouped member
    # HSGP 1:prod(modes) hoisting, and active-width stack checks, enabling
    # end-to-end Python/JAX export of record-member HSGP and random-effect
    # charts (test/rk_member_centering.jl).
    # RK 0.2.45 (8c8415b4) recognizes computed coefficients in bound Gaussian
    # design products, including both spellings in the HSGP overlay check.
    # RK 0.2.47 (12b0b405) exports row and column sums of packed matrices
    # in JAX member charts (test/rk_member_centering.jl).
    # RK 0.2.67 (fe73e8b5) exports row gathers of a packed matrix, which the
    # grouped HSGP of a record member reads (test/rk_member_centering.jl). It
    # also has 0.2.59's repair of a cell factor graph's bound data prefix.
    # RK 0.2.75 (51819b4e) has 0.2.73's repair of the guard on a hoisted plate
    # invariant: from 0.2.63 on, evaluating a model whose group-level scale
    # prior is computed from data could call `nothing` (test/rk_fitted_state.jl).
    # RK 0.2.135 (97bb17f9, main) translates to C++ a factor column's coding,
    # `findfirst(isequal(label), levels)` over text, categorical labels and
    # integers, and binds a Vararg helper's source (test/rk_cpp_cells.jl).
    # RK 0.2.141 translates `similar` and `logbeta`, which a cell `Dirichlet`
    # with a sampled concentration reads, and RK 0.2.145 (c5acef58, main)
    # `length` of a number, which a shares cell with one bound per cell takes
    # (test/rk_cpp_cells.jl). RK 0.2.175 keeps a prepared gradient buffer at
    # its seeded length, so a grown cell vector no longer makes the next Enzyme
    # gradient write past it (test/nlme_view.jl); 0.2.184 (98b36144, main)
    # shares a freshly packed row between cells again.
    # RK 0.2.142 builds provider kernels with named endpoints from expressions.
    # RK 0.2.146 accepts read-only `do` blocks in compiled helpers.
    # RK 0.2.159 tracks selected rows through callable inputs.
    # RK 0.2.160 infers nested helpers and calls to a bound kernel.
    # RK 0.2.166 keeps a typed input named zero distinct from the function
    # called by a summed plate (test/rk_observation_source_names.jl).
    # RK 0.2.169 preserves bound types in plate calls in density graphs.
    # RK 0.2.178 keeps bound mean and std calls translatable in JAX.
    # RK 0.2.187 lists inputs the new-group calculation reads, including checks.
    # RK 0.2.196 resolves the bound type calls used by Bessels.jl in JAX.
    # 6ba283b1 (main, 0.2.208) reads a dotted call's slice of a reshaped view in
    # place, so a correlated block's cross-term feature allocates nothing in a
    # prepared program (test/rk_centering_cells.jl).
    # 0.2.218 / 0.2.219: under branch_arms = "all" a table of one row, and rows
    # whose bound conditions skip a failing lookup, keep the density type of any
    # other binding. 0.2.235 (8283f4e8, main): so does the gradient's type
    # (test/rk_growing_tables.jl).
    # 0.2.286 (18c9f3de, main): the JAX, C++ and JavaScript back ends are packages
    # of their own, which the tests that ask for code load.
    ("ReactiveKernels",   "https://github.com/nsiccha/ReactiveKernels.jl.git",   "18c9f3dea37bc61892e31cd8ea66b6d711c63b8c"),
    # RKPPL left the ReactiveKernels monorepo for its own repository
    # (ReactiveKernels decision 1uhlp4d). RKPPL 0.1.396 accepts Boolean
    # `coupled` cell metadata for direct charted export of walk innovations.
    # When the RK pin moves, keep this revision's [compat] consistent with it.
    # 0845fb80 (master merge of RKPPL 0.1.398, db8115ea) keeps a cell's
    # per-index aliases hygienic, so a response may be named `total` (snag
    # rkppl-group-tota-c0087cbe; test/scan_deterministic.jl).
    # e9b775d0 (master merge of RKPPL 0.1.399) contains 0845fb80 and
    # admits `Chi` and `Chisq` as sampled-parameter priors.
    # 48c5761c (master merge of RKPPL 0.1.400, fd0bc5ba) reads a literal range
    # as a slice of the array it indexes, so `s = sum(M[2:3, :])` builds (snag
    # rkppl-literal-ra-386ee72e; test/rk_range_colon_reads.jl).
    # 6aa1779c (master merge of RKPPL 0.1.402, 360a9f7d) contains 48c5761c and
    # lets a `@plate` definition cell read a matrix entry at the loop index, so
    # a lone `M[i, 2]` builds on RKBRMI (snag plate-cell-entry-0ee25c6b;
    # test/plate_matrix_rows.jl).
    # RKPPL 0.1.404 keeps sums of scan trajectories at model scope even when
    # their initial values depend on a sampled scale (test/plate_scan.jl).
    # RKPPL 0.1.411 (3ab017e6) charts scoped plate vectors (0.1.408) and plate
    # matrices with a shared column count and varying rows in JAX (0.1.411),
    # used by `rk_centering_cells` for record-member HSGP and random-effect blocks.
    # RKPPL 0.2.20 infers site roles by activity analysis, without `@generate`.
    # It draws an omitted response from the law its density states and
    # prepares a selected generated query, `prepare_generated(bound, names)`.
    # A caller-owned latent law is a distribution when it has a `sampling_draw`
    # and a density whose site stays a parameter when it has none.
    # RKPPL 0.2.22 (2405c821) keeps nested observation projections local to
    # their plate, so an input may be named `subject` (test/component_member_reading_group.jl).
    # RKPPL 0.2.25 (5aac910e) restores filtered and nested comprehensions
    # and lazy generator arguments (test/model_comprehensions.jl).
    # RKPPL 0.2.44 (cf9787bf) sizes omitted responses from the design before
    # binding shared plate arguments (test/rk_activity_roles.jl).
    # RKPPL 0.2.46 (6ad5b03b) keeps fitted aliases separate from current
    # predictor inputs when a model is bound again (test/runtime_numeric_settings.jl).
    # RKPPL 0.2.50 (18187a4f) exposes generated_dependents for assignments
    # that read an omitted response (test/rk_activity_roles.jl).
    # RKPPL 0.2.51 (df813c12) lists both observed outcomes of a joint law.
    # RKPPL 0.2.52 (1763d59d) lists generated sampled sites by their authored
    # paths so replay can retain independent draws inside a component.
    # RKPPL 0.2.70 (713c8eb3) reads an operator broadcast written as a function,
    # `(-).(x)`, inside a response as `.-x`. RKBRMI writes a model value's
    # negation that way (test/rk_fused_negation.jl).
    # RKPPL 0.2.76 (21740126) gives a dotted `@plate` cell's observation record
    # the cell's own linked scale, `sigma[i]` of `sigma = exp.(log_sigma)`, not
    # the whole vector (test/nlme_estimation_ext.jl, per-cell Gaussian scales).
    # RKPPL 0.2.78 (cd46ffc5) translates a plate's joint cell latents to C++:
    # a cell latent whose geometry gives `@kernel` endpoints, such as BRM's
    # cell `Dirichlet` (test/rk_cpp_cells.jl).
    # RKPPL 0.2.80 (461b60a0) translates a plate cell that observes a vector of
    # its own length to C++ (test/rk_cpp_cells.jl, `ragged_shares`).
    # RKPPL 0.2.83 (d189f42a) finds a sum computed in an earlier `@plate` over
    # another input again, so a cell's factors keep the rows that sum reads
    # (test/rk_producer_plate_locality.jl).
    # RKPPL 0.2.84 builds models with captured graph laws. 0.2.85 exposes
    # captured function inputs through `bound_inputs`, 0.2.89 binds data a
    # captured kernel reads whole, and 0.2.91 resolves captures in filters.
    # RKPPL 0.2.94 (69764cef) draws Normal arrays with each plate member's
    # own key (test/rk_collection_resample.jl).
    # RKPPL 0.2.96 protects generated calls to sum when an observation has
    # that name (test/rk_observation_source_names.jl).
    # 0.2.95 recognizes rebuilt child kernels on SMC resume. 0.2.97 reuses
    # construction instructions for direct calls to bound child kernels.
    # 0.2.100 recognizes captured laws and helpers on SMC resume. 0.2.101
    # resolves bound helpers while preparing data for JAX export.
    # 0.2.110 exposes the keyed generator's kernel and ordered ports.
    # 0.2.112 binds the functions a model captures in its C++ entries, instead
    # of taking them as inputs (the completions in test/rk_cpp_cells.jl).
    # 0.2.118 exposes the compact LKJ transform to JAX for field SVI.
    # 0.2.122 lowers mixtures of one family's shape-scale components, such as
    # `Gamma.(1.0, s)` beside `Gamma.(1.0, 0.25)` (test/rk_shape_scale_mixtures.jl).
    # 0.2.123 draws an omitted `Ordinal` response, reading its tags as spelling
    # (test/omitted_coarsened_response.jl).
    # 0.2.124 reads a -Inf interval response as a row open below
    # (test/rk_interval_open_below.jl).
    # 0.2.127 generates one program whatever the outcome tables' row counts
    # (test/rk_reprocess_rows.jl).
    # 0.2.130 (c92b375f) compiles the SMC bridge and moves once for every
    # density type (test/smc.jl).
    ("ReactiveKernelsPPL", "https://github.com/nsiccha/ReactiveKernelsPPL.jl.git", "c92b375ffe26a5c103a754c3a52e884ea8911adb"),  # master
    # Includes the revision of OutputSignatures required by ReactiveKernels.
    ("OutputSignatures",  "https://github.com/nsiccha/OutputSignatures.jl.git",  "fbb9bedbd8710d3284791ab52d1df0361443bbdf"),  # main
    # MutatingFunctions 0.1.6 supplies the dense arithmetic adapters now
    # consumed by RK, retaining concrete-call apply!! specialization. 0.1.10
    # (7f029c3e, main) has apply_fixed!! (0.1.9), which RK 0.2.175 requires.
    ("MutatingFunctions", "https://github.com/nsiccha/MutatingFunctions.jl.git", "7f029c3e7e7bae54c2cda8ff41c3b0d20bc359da"),  # main
    # d37cb0b4 (Enzyme 0.13.216 dogfood, libEnzyme build 4be29b19): contains
    # 93c452bd, Base concatenation of views, reshapes and transposes of Arrays
    # beside dense or Const arrays in Reverse and Forward (snag
    # native-reverse-t-6d51cae6), which a totals cell's `hcat` design read at
    # its rows needs; EnzymeCore 0.8.27 comes from its `lib/EnzymeCore`.
    # 3e707d79 (libEnzyme build 1797ad22) contains d37cb0b4 and 7a886d9, the
    # static-activity Reverse repair (Enzyme snag static-reverse-s-f9483e9c):
    # a load through a select or phi that merges Const data with active data,
    # which RKPPL's compact-cell AD (`prepare_compact_cell_ad`) runs into under
    # plain Reverse when the sparse Laplace differentiates an `@plate` cell.
    # 3a89b497 includes the compact nested-AD overlay repairs; its declared
    # libEnzyme is 782c9d95, the sum-factor producer's tested native pair.
    # a6458e9c (libEnzyme 782c9d95) repairs ordinary Reverse over
    # constant plan fields and compact grouped overlays.
    # 0e251cfb (libEnzyme build 782c9d95) also fixes second derivatives
    # through dynamic calls on Julia 1.10 (Enzyme snag compute-an-ordin-902b6418),
    # including the lower-bounded completion's ParameterGeometry callbacks.
    # 5325554c keeps that libEnzyme build and repairs erfcx derivatives in
    # positive tails through third order (Enzyme snag erfcx-positive-t-db1c8c84).
    # Embedded Laplace needs those orders for scaled-tail likelihoods.
    # 5325554c also contains the wide-plan tuple-field typing repair used by
    # large compact partitions (32d31ca; same libEnzyme build 782c9d95).
    # 68ed90fe declares libEnzyme 2063db12, repairing the integer division
    # fold that stopped grouped-HSGP partition gradients on Julia 1.10.
    # ae936763 (libEnzyme build 0dd21172) includes 71c203f9: Julia 1.10
    # inference preserves nested reduction types during ordinary Reverse,
    # including sum(sum, columns) after matrix-valued plate helpers.
    # 93e89fc8 / libEnzyme 7f957e67 also supplies the concurrent-GC repair.
    # 474fd636 / libEnzyme df199913 preserves JIT symbols from augmented
    # reverse helpers under Forward, including the digamma partials needed
    # by ordinary negative-binomial compact-cell HVPs.
    # 330b3578 / libEnzyme 2b1f1cfe: the Forward derivative of a division no
    # longer squares its divisor (Enzyme todo 0g6ywzj), so a cell's third order
    # through log(erfc(t)) stays finite in the tail; it also carries the logger
    # repair (Enzyme snag nested-forward-o-206e01ab) that lets a nested
    # derivative first compile under a TestLogger, as @test_logs does here.
    # 07842f2e / libEnzyme fce75191 carries both, and adds the repair for
    # "Illegal cached pointer" from an array element read in a loop, which
    # 330b3578 raised in a nested @plate cell's sparse Laplace HVP and in
    # nlme_integrated.jl (Enzyme snag dogfood-tip-ille-519c9d56).
    # 6053067f / libEnzyme 3425ed9c types floating-point tuple stack slots
    # throughout Reverse, so derived-scale blocks wider than four margins
    # differentiate without changing BRM's block pass (reverse-untyped-a117a92b).
    # de016556 / libEnzyme c1743bf9 retains those fixes and frees constant
    # loop-count caches after Forward over Reverse. Repeated sparse Laplace
    # cell HVPs otherwise retain native memory (forward-over-rev-f93d10bc).
    # d3189970 / libEnzyme 33709d12 contains 6053067f and repairs ordinary
    # Reverse through returned memory (Enzyme snag ordinary-autoenz-6cf1298d):
    # the ordinary AR/DAR and smooth readers in rk_values.jl segfaulted
    # on Julia 1.10 under 6053067f, as did the strict `mo1()` summand
    # partition gradient (RK monotonic-summan-c191e14a). It also keeps
    # 842cbefe repairs Forward over Reverse cell HVPs that stopped on
    # "Mismatch codegen type" through a non-inlined
    # `Base.unalias` (julia-1-10-unali-c91b1f15).
    # d3189970 also contains 0fa85df3's 74abe90/7ac58eb: ordinary Reverse of a mixed
    # integer/Float64 select and of a guarded PHI joining scalar stack storage
    # with a boxed broadcast wrapper, which an SVI unit's dormant scalar/vector
    # branch reaches (ReactiveKernels snag brm-retained-poi-a68d4412).
    # 3de90eeb / libEnzyme 33709d12 reuses retained constant-parent shadows
    # in ordinary Reverse, removing the selected-partition allocation slope
    # without changing the model or enabling runtime activity.
    # b2bb4cb6 / libEnzyme f392eba5 contains d3189970 and caches a value that
    # cannot change inside a loop once per loop entry (Enzyme snag
    # reverse-generato-03b2003d), so a multiresolution gmrf reader's generator
    # sum no longer tapes its captured arrays once per basis term.
    # cecb571a / libEnzyme 7f23cb72 contains 74ce4afc / libEnzyme 08f0e8d9, which
    # proves that the reader cannot reach a fresh output array (Enzyme snag
    # residual-per-ter-5c58955b), and repairs a static Reverse failure on a unit
    # problem from RK 0.1.92 on (RK snag unit-problem-act-e546d3bd).
    # 0cdbe188 / libEnzyme 3a825a54 contains cecb571a and adds Forward and Reverse
    # rules for LAPACK `lascl`, so Forward over Reverse works through a Julia
    # matrix product that reaches BLAS `gemm!`, `syrk!` or `symm!` (Enzyme snag
    # forward-over-rev-dd37e57b). A compact cell's Laplace HVP reaches `gemm!`
    # from RK 0.1.96 on. libEnzyme 3a825a54 is built for Linux x86_64 only.
    # 9b573c63 / libEnzyme 48fe7ef5 contains 0cdbe188 and carries 979b679a, the
    # fix for an LLVM verifier abort on Julia 1.10 when `view` of a `SubArray` of
    # a custom array held on the stack reaches `jl_object_id_`, which RK's
    # `_partition_array_call` meets in `brm_svi_fit` from RK cd58495a on (Enzyme
    # snag native-reverse-p-1a4ac06d); 42a2ee9a, a wrong `ReverseWithPrimal` value
    # when the forward pass skips a call (snag enzyme-autodiff-e13097c4); and
    # 48fe7ef5, a Reverse gradient lost through a fresh array a call fills, as
    # RKPPL's MvNormal slice priors do (snag rkppl-mvnormal-s-1df3d9b3). Linux
    # x86_64 only, like 3a825a54.
    # b80617ba / libEnzyme 5639cd2f, the dogfood tip of 2026-11-18, contains
    # 9b573c63 and cb2b2b1e, the `blas_overwritten_output` repair (Enzyme snag
    # reverse-blas-rul-f21de298): the reverse rules of `gemv`, `gemm`, `symv`,
    # `symm` and `syrk` at `beta == 0`, and of `blascopy!`, clear the adjoint of
    # the output the call overwrote instead of scaling it by `beta`. Before it,
    # one non-finite gradient left a NaN in the shadow of a buffer that
    # DifferentiationInterface reuses, so every later gradient of the same
    # `rk_logdensity_problem` kept NaN entries (BRM snag
    # rk-logdensity-pr-a8c1995e; test/rk_nonfinite_gradient_recovery.jl).
    # 568d6242 / libEnzyme bfb732a1, the dogfood tip of 2026-11-22, contains
    # b80617ba and the repair `dense_solve_views` (Enzyme snag
    # use-ordinary-enz-fd0accd2): ordinary Reverse of a dense real solve
    # `A \ v` whose right-hand side is a strided view of a packed vector. An
    # RKBRMI model-scope `eta = A \ b` reads its declared `b` through such a
    # view; before the repair its gradient raised IllegalTypeAnalysisException
    # in `QRPivoted.getproperty` (ReactiveKernels snag
    # reverse-gradient-6b38cade; test/model_scope_dense_solve.jl).
    # 0997a2c7 / libEnzyme 24b44443 adds `later_store_targets`. A prepared
    # Vecchia row pullback can store its result without copying the constant
    # field geometry (test/nlme_svi_field_rows.jl).
    # b77d0b96 preserves the derivatives of exp(-exp(x)) in the saturated
    # tail, including the third derivative needed for the Laplace score.
    # 1da36241 / libEnzyme 1d733454, the dogfood tip of 2026-11-29, contains
    # b77d0b96 and the repair `taped_gather_index` (b35af335): a saved gather
    # index packed beside an active scalar in a static forward-over-reverse
    # Hessian product. An `AR1Normal` plate cell's Laplace HVPs raised
    # EnzymeRuntimeActivityError there and fell back to reverse over forward
    # (BRM snag ar1normal-plate-a2960527, point 3).
    # 467eb25e / libEnzyme 8778f07b contains fca125e2 and `union_payload_loads`
    # (3d12cdf5): a boxed union load keeps its payload layout, which buffered
    # gradients of a runtime-sized LKJ factor need (Enzyme snag
    # union-ref-fill-o-cf1748eb; the stratified K > 1 law, test/rk_law_overlay.jl).
    # 8d569e33 (0.13.223) contains 467eb25e and f79a726c, which declares
    # libEnzyme 9b12ed29 with `dynamic_entry_reserve_split`: only a split
    # derivative's forward pass reserves a bounded loop's caches, so a row
    # gather `M[idx, :]` no longer fails with "Illegal replace ficticious phi"
    # (Enzyme snag bruno-qtcf-rk-re-2f0e4cdf; grouped `hsgp(x; by=g)` in
    # test/rk_law_overlay.jl, time smooths in test/component_collections.jl).
    # f6e8c624 / libEnzyme 67292cb8 contains 8d569e33 and the repair
    # `constant_rule_arguments` (0d636245, Enzyme snag const-data-in-an-50d406de):
    # a custom rule receives an argument read from constant data as `Const`, so
    # the sparse `mul!` rule of a bound `SparseMatrixCSC` times a model vector no
    # longer builds and accumulates a zero-filled matrix shadow on every gradient
    # (BRM snag sparse-data-matr-1677cc48; test/rk_sparse_data_matrix_gradient.jl).
    # f6e8c624 also includes `undefined_shadow_sret`. Reverse no longer
    # copies a returned record's buffer through the forward pass's undefined
    # shadow, which segfaulted on Julia 1.10 in the cdar fixed map's common
    # mean (Enzyme snag cdar-fixed-frame-290795f7,
    # test/adaptive_cdar_fixed_frame.jl).
    # 0b1958ee / libEnzyme 53a4fcd8 contains f6e8c624 and cc635d02, which
    # registers `reverse_phi_anything_bytes` (Enzyme snag reverse-through-f22f5200).
    # Reverse can differentiate the flattened generator collected by a nested
    # `for` comprehension in test/model_comprehensions.jl.
    # a7ab0d08 (0.13.224) / libEnzyme 9d03586d contains 0b1958ee and registers
    # `boxed_union_layouts` (Enzyme snag reverse-illegal-aea2c249): Reverse on
    # Julia 1.10 keeps the layouts of a boxed union's arms apart, so a helper
    # that returns its view argument or a fresh vector differentiates. A
    # declared cell vector whose law reads a sampled model vector needs it
    # (test/rk_cell_latents.jl).
    # 5296a321 (0.13.224) / libEnzyme 9d03586d contains a7ab0d08 and registers
    # `boxed_constant_argument_slot`: Reverse keeps constant boxed structs
    # untouched, which WarmupHMC 0.3.46+ / 0.3.47 requires before accepting
    # `scale_centering = true` on `MarkovChain`s (snag markovchain-leve-166430a8).
    # 6dc0c7a9 (0.13.224), the dogfood tip of 2026-12-16, contains 5296a321 and
    # 5ee9f516 (`guarded_curvature`): Forward over Reverse keeps the curvature of
    # a guarded expression whose first-order adjoint is zero. At the zero mode of a
    # shared Poisson field the Laplace Newton step otherwise read curvature 0
    # instead of -1 (test/laplace_shared_prefix.jl). It also contains 63cfa9f0, the
    # guarded slot of a union that carries a boxed value (Enzyme snag
    # ordinary-reverse-0594d051; "dormant branch" in test/nlme_svi_owned.jl).
    # a4c896f4 (0.13.224) / libEnzyme f281abbb contains 6dc0c7a9 and registers
    # `union_return_null_box` (Enzyme snag dogfood-runtime-d7aa5f73): Reverse
    # differentiates a reduction over a generator, which returns a union stored
    # unboxed. The caller-defined `sum_of(exp(dg[k]) for k in 1:n3)` in
    # test/model_comprehensions.jl otherwise stops with an
    # EnzymeRuntimeActivityError.
    # 5270f5c2 (0.13.228) / libEnzyme 5179460b contains 6bd17414 and still
    # registers `forwarded_references`: Reverse keeps the layouts of a
    # Matrix{Bool} and a BitMatrix separate in the grouped HSGP space-time panel
    # (test/nlme_svi.jl). It also registers `bypassed_use_adjoints` (Enzyme snag
    # reverse-nan-for-eea5b19e): Reverse gives a zero, not NaN, for a product
    # such as `upper * (1 / mu)` at `upper = Inf` that the taken path never
    # reads. The truncated `family_by` response with one `hi = Inf` in
    # test/family_by.jl needs it.
    # 53b9a1d3 (0.13.228) / libEnzyme 234703ec contains 5270f5c2: Reverse
    # differentiates a loop over a tuple of two block types, which Julia boxes.
    # A cdar level frame with a Gaussian and a Student-t random intercept is such
    # a loop (test/adaptive_cdar_level_policy.jl). Before dogfood c49f1dc8 /
    # libEnzyme e6ad205c it stops with an EnzymeRuntimeActivityError (BRM snag
    # cdar-level-frame-bc14fc2c). Commits from c49f1dc8 up to 53b9a1d3 cannot
    # differentiate the nested `for` comprehension over a view in
    # test/model_comprehensions.jl; 53b9a1d3 registers its repair,
    # `recomputed_shadow_fields` (Enzyme snag reverse-of-a-col-56ab0a5e). It also
    # registers `grown_tape_slots`, without which a collection on another thread
    # can crash the learned-order map in test/adaptive_centering_threads.jl
    # (Enzyme snag brm-learned-orde-66bcd8a1).
    ("Enzyme",            "https://github.com/nsiccha/Enzyme.jl.git",            "53b9a1d3db4d53e751aae02dd1ee7194e9f89d48"),  # dogfood
    # BridgeStan's dogfood line (its `julia` subdirectory is developed) raises a
    # Stan rejection, a `std::domain_error`, as `BridgeStan.StanDomainError`,
    # which StanBlocks 0.2.97's target answers with -Inf (snag
    # bridgestan-repor-a8186a3d; test/stan_rejection_scale_overflow.jl).
    ("BridgeStan",        "https://github.com/nsiccha/bridgestan",               "361a8f9b38b6c316446a26832bfbfb15da157ef1"),  # dogfood
]

# Derive every host mirror from the pins so newly added dependencies also
# avoid a public clone when their exact revision is already available locally.
# The resolver falls back to the public origin if the mirror or revision is absent.
# A mirror named other than its package (BridgeStan's repository is
# `bridgestan`) is listed here.
const MIRROR_NAMES = Dict("BridgeStan" => "bridgestan")
# A package that is a directory of its pinned repository rather than its root.
const PACKAGE_SUBDIRS = Dict("BridgeStan" => "julia")
# The packages nested in the pinned ReactiveKernels checkout.
const RK_NESTED_PACKAGES = (
    "ReactiveKernelsDistributionKernels",
    # The back ends behind `jax_source`, `cpp_source` and `js_source`.
    "ReactiveKernelsJAX", "ReactiveKernelsCpp", "ReactiveKernelsJS",
    # The v1 SB-parity sweep (test/sb_sweep_*.jl) consumes the inventory
    # models' exact data bindings from here — no transcription.
    "ReactiveKernelsPPLExamples",
)
package_mirror(name) = joinpath(homedir(), ".local", "state", "kb-agents", "git-mirrors",
    "$(get(MIRROR_NAMES, name, name)).jl.git")

# The KB resolver's dogfood-libEnzyme step, printed by the public
# `dogfood_libenzyme_program` of Claude's `lib-resolve.sh` (the one
# implementation; skill enzyme-use, "Bringing dogfood into an environment"
# step 4, whose LOCKSTEP note names this consumer): it reads the developed
# Enzyme's `deps/dogfood_libenzyme.toml`, checks this host's build against its
# SHA256SUMS, writes `Enzyme_jll`'s library paths into the ignored
# `test/LocalPreferences.toml`, and errors where the build is missing.
function apply_dogfood_libenzyme()
    lib = get(ENV, "BRM_TEST_KB_RESOLVER",
        joinpath(homedir(), "github", "nsiccha", "Claude", "lib-resolve.sh"))
    isfile(lib) || error("""
        The pinned Enzyme is the dogfood line, which runs against its own
        libEnzyme build; only the KB resolver ($lib, missing here) applies it.
        Set BRM_TEST_KB_RESOLVER to Claude's lib-resolve.sh, or run on a KB
        fleet host that has the build (skill enzyme-use).""")
    step = read(Cmd(["bash", "-c",
        "source \"\$1\" >/dev/null && dogfood_libenzyme_program resolve", "_", lib]), String)
    include_string(Main, step, "dogfood_libenzyme")
    return nothing
end

# Julia 1.11+ rejects a URL source alongside a path develop of the same
# package. Resolve in a disposable copy so even a hard stop leaves the
# authored pins and comments intact. Only publish the resulting manifest.
function with_resolve_project(f, testenv)
    project = TOML.parsefile(joinpath(testenv, "Project.toml"))
    delete!(project, "sources")
    manifest = Pkg.Types.manifestfile_path(testenv)
    mktempdir(testenv; prefix=".resolve-") do dir
        open(joinpath(dir, "Project.toml"), "w") do io
            TOML.print(io, project)
        end
        # Preserve the existing resolution on reruns. The developed paths
        # are absolute, so they still name the same checkouts in either place.
        staged = joinpath(dir, "Manifest.toml")
        isfile(manifest) && cp(manifest, staged)
        Pkg.activate(f, dir)
        Base.Filesystem.rename(staged, manifest)
    end
    return nothing
end

# Tests and the eight-schools renderer share the same source revisions,
# checkout layout and staged resolution. Only the tests need the RK packages.
function pinned_package_paths(pins)
    store = test_package_store()
    paths = Dict("BayesianRegressionModels" => REPO)
    for (name, url, rev) in pins
        paths[name] = resolve_git_revision_checkout(
            name,
            rev;
            cache_root=store,
            mirror=package_mirror(name),
            origin=url,
            subdir=get(PACKAGE_SUBDIRS, name, ""),
        )
    end
    # Before the precompile, which a run's time limit can stop. This run's pins
    # were just marked used, so they are safe.
    evict_unused_checkouts!(store)
    # Enzyme's EnzymeCore is its nested `lib/EnzymeCore` (Enzyme's
    # `[sources]`, which Pkg 1.10 ignores).
    paths["EnzymeCore"] = joinpath(paths["Enzyme"], "lib", "EnzymeCore")
    paths["RecipesBase"] = joinpath(pop!(paths, "Plots"), "RecipesBase")
    for (name, subdir) in PACKAGE_SUBDIRS
        paths[name] = joinpath(paths[name], subdir)
    end
    optimization_root = pop!(paths, "Optimization")
    paths["OptimizationBase"] = joinpath(optimization_root, "lib", "OptimizationBase")
    paths["OptimizationOptimJL"] = joinpath(optimization_root, "lib", "OptimizationOptimJL")
    return paths
end

# A manifest from an earlier run can still develop a package that `PINS` no
# longer names, at that run's checkout. SciMLBase moved back to the registry this
# way, and its old checkout is below the version the environment now requires.
# Dropping path and version lets Pkg choose a registered release. Checkouts
# outside `store` are the user's own and stay.
function release_unpinned_checkouts!(manifest, paths; store=test_package_store())
    isfile(manifest) || return String[]
    data = TOML.parsefile(manifest)
    released = String[]
    for (name, entries) in get(data, "deps", Dict{String,Any}()), entry in entries
        haskey(paths, name) && continue
        startswith(get(entry, "path", ""), joinpath(store, "")) || continue
        delete!(entry, "path")
        delete!(entry, "version")
        push!(released, name)
    end
    isempty(released) || open(io -> TOML.print(io, data), manifest, "w")
    return sort!(released)
end

function setup_environment(env, paths)
    with_resolve_project(env) do
        release_unpinned_checkouts!(Pkg.Types.EnvCache().manifest_file, paths)
        Pkg.develop(PackageSpec[
            PackageSpec(path=path) for (_name, path) in sort!(collect(paths))
        ])
        Pkg.instantiate(; allow_autoprecomp=false)
    end

    # Apply preferences and precompile in the actual environment.
    # Instantiating again would reintroduce the authored URL sources.
    Pkg.activate(env)
    apply_dogfood_libenzyme()
    Pkg.precompile(; already_instantiated=true)
    return nothing
end

function main()
    paths = pinned_package_paths(PINS)
    # Nested monorepo packages develop from the pinned ReactiveKernels
    # checkout (same revision, no separate pins).
    for name in RK_NESTED_PACKAGES
        paths[name] = joinpath(paths["ReactiveKernels"], "packages", name)
    end
    setup_environment(TESTENV, paths)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
