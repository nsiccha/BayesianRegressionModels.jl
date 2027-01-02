module BayesianRegressionModels

# @brm macro — parses a formula block, produces a BRMI (BRM
# intermediate: expression tree + column metadata).
using OrderedCollections
include("authored_documentation.jl")
include("operand_walks.jl")
include("macro.jl")
include("builder_interpreter.jl")
include("components.jl")
include("component_settings.jl")
include("component_collections.jl")
include("component_observers.jl")
include("component_group_effects.jl")
include("groups.jl")
include("ar1_normal.jl")

# Introspection helpers on a BRMI -- outcomes / linear predictors /
# grouping factors / continuous & categorical predictors / RE terms.
# Used by web-macro's auto-PPC detector (and any downstream code that
# wants the model shape without re-walking the operations dict).
include("introspection.jl")

# Numerical and distribution dependencies shared by the preparation layer and
# both backends (SBBRMI, RKBRMI).
using LogExpFunctions, InverseFunctions, Distributions, Libdl,
      LogDensityProblems, LinearAlgebra, SpecialFunctions, Random, Statistics
using StaticArrays: SMatrix, SVector, MMatrix, MVector
using SparseArrays: SparseMatrixCSC, sparse, spzeros, spdiagm, nonzeros, rowvals, nzrange, blockdiag
using Bessels: besselk, besselk0, besselk1
import SparseArrays
import PowerScaling
import Treebars
using Treebars: ProgressNode
import FixedEffects
# Fitting-time packages (KLU, Krylov, KrylovKit, LimitedLDLFactorizations,
# MCMCDiagnosticTools, MUMPS, SelectedInversion, SparseMatrixColorings) are weak
# dependencies: a consumer that fits loads them, and BRM's extension for each;
# a `car` term needs SelectedInversion to build.
include("fitting_extensions.jl")
using StatsBase: AbstractWeights, AnalyticWeights, FrequencyWeights,
                 ProbabilityWeights, UnitWeights, Weights,
                 aweights, counts, fweights, inverse_rle, pweights, uweights, weights
import CategoricalArrays as CA
import StatsFuns
using Preferences: @load_preference
using StatsFuns: normcdf, norminvcdf
include("traceable_definitions.jl")
include("likelihood_distributions.jl")
include("hidden_markov.jl")
include("censored_delays.jl")
include("preparation_basis.jl")
include("preparation_hsgp.jl")
include("hsgp_group_projection.jl")
include("formula_markers.jl")
# The Stan backend's vocabulary as neutral and RK code asks for it; the Stan
# side answers in sb_vocabulary.jl (snag `stanblocks-and-b-0e9cf921`).
include("stan_vocabulary.jl")
include("stan_backend_functions.jl")
include("ode.jl")
include("gmrf_precision.jl")
include("gmrf_interpolation.jl")
include("gmrf_vecchia.jl")
include("gmrf_vecchia_predict.jl")
include("gmrf_vecchia_local.jl")
include("gmrf_multiresolution.jl")
include("gmrf_multiresolution_reads.jl")
include("formula_validation.jl")
include("prepared_metadata.jl")
include("preparation_replay.jl")
include("preparation_numeric.jl")
include("generated_names.jl")
include("backend_plan.jl")
include("formula_products.jl")
include("observation_selection.jl")
include("preparation_program.jl")
include("preparation_priors.jl")
include("prepared_model.jl")
include("family_by.jl")
include("ragged_rows.jl")
include("rw2_walk.jl")
include("preparation_kernel.jl")
include("preparation_shapes.jl")
include("preparation_plate_shapes.jl")
include("julia_values.jl")
include("julia_cells.jl")
include("cell_values.jl")
include("preparation_responses.jl")
include("preparation_term_priors.jl")
include("optional_priors.jl")
include("grouping_addresses.jl")
include("level_correlation.jl")
include("preparation_terms.jl")
include("car_separation.jl")
include("preparation_gp.jl")
include("preparation_space_periodic.jl")
include("preparation_gmrf.jl")
include("preparation_cell_formulas.jl")
include("preparation_structured.jl")
include("rk_backend.jl")
include("rk_ast.jl")
include("rk_family_by.jl")
include("image_programs.jl")
include("rk_callable_source.jl")
include("rk_law_overlay.jl")
include("rk_distribution_statistics.jl")
include("rk_statistical.jl")
include("rk_gmrf.jl")
include("statistical_preparation.jl")
include("statistical_models.jl")
include("rk_missing_values.jl")
include("rk_values.jl")
include("rk_r2d2.jl")
include("rk_hsgp_graph.jl")
include("rk_components.jl")
include("rk_smooth_program.jl")
include("rk_space_periodic.jl")
include("rk_observation_source.jl")
include("rk_callable_terms.jl")
include("rk_kernel_values.jl")
include("rk_offset_reductions.jl")
include("rk_submodel_values.jl")
include("rk_omitted_cells.jl")
include("rk_structured.jl")
include("rk_multigroup_replay.jl")
include("rk_observations.jl")
include("rk_car_separation.jl")
include("rk_data_assignments.jl")
include("conditional_levels.jl")
include("rk_reprocess.jl")
include("rk_generated_replay.jl")
include("rk_design_binder.jl")
include("rk_condition_groups.jl")
include("rk_fitted_state.jl")
include("rk_smooth_replay.jl")
include("rk_source_text.jl")
include("cut.jl")
include("rk_gmrf_predict.jl")

# SBBRMI — StanBlocks backend. Lowers a BRMI into a StanBlocks SlicModel
# so it can be compiled by BridgeStan / fit via Stan. StanBlocks is a weak
# dependency (snag `stanblocks-and-b-0e9cf921`, user pick `079l8hv`): what
# these files keep is backend-neutral lowering the RK backend shares, and the
# definitions that use StanBlocks are ext/BayesianRegressionModelsStanBlocksExt.
include("sbimpl.jl")
include("sb_gmrf.jl")
include("sb_gmrf_multiresolution.jl")
include("sb_marginal_ranef.jl")
include("sb_cell_julia.jl")
include("sb_true_false.jl")
include("sb_hidden_markov.jl")
include("sb_cell_formulas.jl")
include("sb_distribution_statistics.jl")
include("sb_plate_outputs.jl")
include("component_backends.jl")
include("component_cells.jl")
include("component_collection_cells.jl")
# Fusion-append artifacts + SB reference numbers (RK-side driver inputs).
# After sbimpl (SBBRMI) and the RK planner/AST above; RK-free — the
# bound-plan translation lives in the ReactiveKernels extension.
using Serialization
include("callable_identity.jl")
include("rk_artifact.jl")
include("sb_affine.jl")
include("sb_censored_delays.jl")
include("model_comprehensions.jl")
include("cell_total_coordinates.jl")
include("named_terms.jl")
include("lower_bounded_shares.jl")
include("total_effects_plan.jl")

# S2Z geometry kernel — implicit Helmert, Sean's rho partial map and the
# per-cell Fisher reliability candidate. Shared by SBBRMI emission, the
# offline selector and audits; Stan codegen arrives with the planner.
include("s2z_kernel.jl")
include("s2z_plan.jl")
include("s2z_select.jl")

# BRMDescriptor — ONE authoritative executable semantic model descriptor.
# Collapses the GenerativePlan (what BRM emitted), introspection.jl (the
# formula shape), the preproc record (dataframe provenance) and StanBlocks'
# own `stan_descriptor` (the executable half) into one reflectable value with
# derived operations, so a consumer mounts a declaration without keeping any
# parallel registry of its own.
include("descriptor.jl")
# The same identity and input inventory for the program an RKBRMI runs, which
# builds no Stan program (a law with no Stan form is described too).
include("rk_descriptor.jl")
include("rk_cpp_data.jl")
include("transform_constants.jl")

# Post-fit prediction modes — population-level ("no random effects") and
# transported ("same draws, new covariates / new group levels") prediction.
# Both are unconstrained-draw-matrix operations whose correctness depends on
# the emitted random-effect parameterization, so they live next to the emitter
# rather than being re-derived (differently) in every consumer.
include("prediction.jl")
include("grouped_hsgp_blocks.jl")
include("population_model.jl")
include("response_pruning.jl")
include("coordinate_transport.jl")
include("progress.jl")
include("nlme_view.jl")
include("nlme_connected.jl")
include("nlme_joint_start.jl")
include("nlme_conditional.jl")
include("fixed_hyper.jl")
include("nlme_start.jl")
include("nlme_laplace_coloring.jl")
include("nlme_laplace.jl")
include("nlme_laplace_structured.jl")
include("nlme_laplace_factors.jl")
include("nlme_laplace_sparse.jl")
include("rw_laplace_coordinates.jl")
include("cdar_laplace_coordinates.jl")
include("nlme_laplace_gaussian.jl")
include("nlme_laplace_gmrf.jl")
include("nlme_laplace_sum_solver.jl")
include("nlme_laplace_matrixfree.jl")
include("nlme_laplace_preconditioner.jl")
include("gmrf_preconditioner.jl")
include("gmrf_tracked_reference.jl")
include("nlme_laplace_width.jl")
include("nlme_laplace_plan.jl")
include("nlme_laplace_sampled.jl")
include("start_values.jl")
include("start_terms.jl")
include("start_prior.jl")
include("start_components.jl")
include("laplace_start.jl")
include("laplace_mode.jl")
include("laplace_integration.jl")
include("laplace_ladder.jl")
include("nlme_fit.jl")
include("nlme_two_stage.jl")
include("nlme_svi_ownership.jl")
include("nlme_svi_separators.jl")
include("nlme_svi_cell_units.jl")
include("nlme_svi_regroup.jl")
include("nlme_svi.jl")
include("nlme_svi_device.jl")
include("nlme_svi_device_state.jl")
include("nlme_svi_fields.jl")
include("nlme_svi_field_centering.jl")
include("nlme_svi_streaming.jl")
include("nlme_svi_laplace_plan.jl")
include("nlme_svi_laplace_quadrature.jl")
include("nlme_svi_laplace.jl")
include("nlme_svi_laplace_carry.jl")
include("nlme_svi_laplace_prior.jl")
include("nlme_svi_laplace_streaming.jl")
include("nlme_svi_laplace_fit.jl")
include("nlme_svi_optimizer.jl")
include("nlme_svi_slices.jl")
include("nlme_svi_sd_bound.jl")
include("smc.jl")
include("smc_streaming.jl")
include("filter.jl")
include("filter_smc.jl")
include("covariate_resampling.jl")
export modeled_covariates
using SHA: sha256
include("description.jl")
include("adaptive_centering.jl")
include("adaptive_centering_projection.jl")
include("adaptive_centering_means.jl")
include("adaptive_population_centering.jl")
include("rk_adaptive_centering.jl")
include("rk_adaptive_population.jl")
include("adaptive_cdar_coordinates.jl")
include("adaptive_centering_cells.jl")
include("adaptive_centering_scales.jl")
include("rk_centering_cells.jl")
include("posterior_diagnostics.jl")
include("rk_reporting.jl")
include("rk_description.jl")
# The values of one component call in an RK graph, by its `submodel=` address.
include("rk_component_values.jl")
# A `MixtureModel` response's component membership on RKBRMI, replayed from
# unconstrained draws through the RK graph (role `:membership`).
include("rk_membership.jl")
# Per-draw random-effect SDs, correlations and per-level effects, read from
# the emitted carriers through the descriptor and the description metadata.
include("ranef_draws.jl")
include("multigroup_readers.jl")

# PowerScaling.jl adapter and SBBRMI input assembly. After the descriptor
# and diagnostics, whose coordinates and draw conventions it stands on.
include("powerscale.jl")

# Conditional effects — bambi `interpret`-style predictions / comparisons /
# slopes on reprocessed grids. The `:mean` engine constrains fitted draws
# on the reprocessed problem through BridgeStan directly (transformed
# parameters only, no RNG), in the StanBlocks extension; `:predict` selection
# cannot reach them because StanBlocks offers only `:draw` generated
# quantities there.
include("conditional_effects.jl")
include("draw_trees.jl")
include("draw_tree_axes.jl")
include("model_view.jl")
# The names a typed model may call. A new export for formulas is entered there,
# in the list or, with its reason, among the exclusions.
include("formula_screen.jl")

# Public surface. The macros and value types everything downstream
# (web-macro, downstream extensions, tests) reaches for.
export @brm, @n, @x, @getproperty
export BRMComponent, brm_components, brm_collections
export brm_subject_value
export assign, effect, r2d2, doublepipe, gr, mm, gp, offset, zscale, center, standardize, constant, protect, factor
export restricted
export family_by, FamilyBy
export LKJCovarianceFactor, MvNormalCholesky
export Flat, TotalEffectBlock, total_effect_blocks, recover_population_draws, select_total_centeredness
export S2ZEffectBlock, s2z_effect_blocks, recover_s2z_draws, select_s2z_rho,
       select_s2z_centeredness
export brm_s2z_contrast, brm_s2z_theta, brm_s2z_deviations, brm_s2z_effects, brm_s2z_recover_rng,
       brm_s2z_group, brm_s2z_group_deviations
export brm_total, brm_total_recover_rng, brm_total_deviations, brm_total_location
export weighted, AbstractWeights, AnalyticWeights, FrequencyWeights,
       ProbabilityWeights, UnitWeights, Weights,
       aweights, fweights, pweights, uweights, weights
export brm_rw2_coordinates
export me, mi, s, t2, ar, dar, rw, cdar, car, gmrf, mo, mo1, hsgp, cov_by, multigroup, OrderedLogistic, Ordinal,
       OrdinalStructure, Cumulative, StoppingRatio,
       OrdinalLink, LogitLink, ProbitLink, CloglogLink, Horseshoe,
       CategoricalLogit, ZeroInflatedPoisson, HurdlePoisson, NegativeBinomial2,
       BetaBinomial, BetaBinomial2, CircularVonMises, SkewDoubleExponential,
       sb_group_demo, addprop
# TruncatedNormal top-level marker + kernel/ragged group-local term surface.
# (A former whole-model parametric response marker was shed as dead code;
# the shared-bucket + `kernel(...)` composition is the current idiom.)
export TruncatedNormal, kernel, ragged
export ode_rk45, ode_bdf
# A plate's grouping by a data column, and per-group AR(1) residuals in its cells.
export groups, AR1Normal
# A sequence observed through a hidden Markov state, in a `@plate` cell.
export HiddenMarkov
export brm_multinomial, brm_multinomial_lpmf, brm_multinomial_lpmfs, brm_multinomial_rng
# Julia-native response-family composition. `truncated` and `censored` are the
# exact Distributions.jl functions; `interval_censored` is BRM's formula marker
# for row-wise interval evidence on either a response or a predictor;
# `coarsened` is its inclusive category-range counterpart for `Ordinal`.
export truncated, censored, interval_censored, coarsened
# Delays with a censored primary event, truncation and a censored secondary
# event (epidist's marginal model); the CensoredDistributions.jl spellings.
export primary_censored, double_interval_censored, PrimaryCensored, DoubleIntervalCensored,
    censored_pmf
# Fusion append API (cross-package: the RK reporter resolves this by name).
export rk_translate_artifact
export rk_artifact_inputs
export rk_bound_data, rk_bound_plan, rk_centering_cells, rk_design_binder, RKDesignBinder
export rk_prior_draws, rk_generated_draws, rk_generated_replay
export rk_new_population_effects, rk_new_population_query, rk_new_population_keys
export brm_fitted_state, BRMFittedState, BRMReplayError
export BRMSVIState, BRMSVILaplaceState, GaussianBlockLaplace, brm_svi_checkpoint
export BRMSVIStart, brm_svi_combine
export BRMSVIOptimizerState, brm_svi_optimizer_checkpoint, brm_svi_resume, BRMSVINonfiniteError
export BRMSMCFit, brm_smc_fit, brm_smc_tune, brm_smc_update, brm_smc_checkpoint, brm_smc_resume, brm_smc_rescore
export BRMSMCCarriedReference, BRMSMCWindowFit, brm_smc_carry
export brm_smc_coordinates, brm_smc_recover
export brm_smc_compare, brm_smc_runs
export BRMFilter, brm_filter, brm_filter_step, brm_filter_stream,
    brm_filter_checkpoint, brm_filter_resume
export BRMFilterSMC, brm_filter_tune
export BRMCutFamily, brm_cut_family, brm_cut_fit, brm_cut_point, brm_cut_propagate, rk_draw_values
export brm_gmrf_predict
export rkppl_model, rk_model, rkppl_source, rkppl_overlay
# Re-export every Distributions.jl family BRM lowers so
# `using BayesianRegressionModels` is the only import a model file needs — no
# `using Distributions` on top (todo `0n9bz7p`, decision `0w84aut`). These are
# `Distributions.*` verbatim, not wrappers. test/exported_families.jl pins that
# every family a lowering seam dispatches on is exported: a new family is
# added here together with its lowering.
export Normal, Exponential, Poisson, Bernoulli, LKJCholesky
export Arcsine, Beta, Binomial, Categorical, Cauchy, Chi, Chisq, Dirichlet,
       DirichletMultinomial, Erlang,
       Frechet, Gamma, Gumbel, InverseGamma, InverseGaussian, Laplace,
       LocationScale, LogNormal, Logistic, MixtureModel, Multinomial, MvNormal,
       NegativeBinomial, NormalCanon, Pareto, Rayleigh, SkewNormal,
       SkewedExponentialPower, TDist, Uniform, VonMises, Weibull
export product_distribution, logpdf
# Re-export the functions SBBRMI spells as Stan builtins (`_sb_julia_stan_builtin`,
# sb_cell_julia.jl) and the links whose `InverseFunctions.inverse` is one of
# them, so `logit(mu) ~ 1 + x` or `Binomial(n, logistic(eta))` needs no
# `using LogExpFunctions` either (snag `logit-link-needs-91302d71`). These are
# the LogExpFunctions/StatsFuns functions verbatim. test/exported_link_functions.jl
# pins that every one is exported: a new spelling is added here with it.
export logit, logistic, logexpm1, log1pexp, log1mexp, logsumexp,
       normcdf, norminvcdf
# Logit-form Bernoulli/Binomial: they take the logit itself and lower to a
# logit-native log-pmf (Stan's `bernoulli_logit_lpmf` / `binomial_logit_lpmf`;
# LogExpFunctions' `loglogistic` / `log1mlogistic` on the Julia side). A
# `Bernoulli(p)` / `Binomial(N, p)` whose `p` is the logistic of a predictor
# lowers to the same forms: on SBBRMI for `logit(p) ~ ...`, `logistic(eta)` and
# `p = logistic(eta)` (`_sb_logit_likelihood!`), on RKBRMI for the first two
# (its response planner), so neither spelling loses accuracy at large |eta|.
# `BernoulliLogit` is re-exported from
# Distributions; `BinomialLogit` is defined alongside the other executable
# likelihood contracts in likelihood_distributions.jl.
export BernoulliLogit, BinomialLogit
# SLIC custom-family bindings must be visible in a caller-supplied model module
# (`brm_descriptor(...; mod=@__MODULE__)`), matching the existing exported
# zero-inflated-Poisson and von-Mises UDF triads.
export brm_ordinal, brm_ordinal_lpmf, brm_ordinal_lpmfs, brm_ordinal_rng,
       brm_ordinal_logcdf, brm_ordinal_logccdf, brm_ordinal_cdf,
       brm_ordinal_range, brm_ordinal_range_lpmf, brm_ordinal_range_lpmfs,
       brm_ordinal_range_rng,
       multi_std_normal, multi_std_normal_lpdf, ranef_b_matrix
export Data, MaybeData, maybedata
export AbstractColumn, MissingColumn, DataColumn, NamedColumn,
       ExprColumn, LikelihoodColumn
export BRMI, BRMBuilder, brm, SBBRMI, RKBRMI, GenerativeDeclaration, GenerativePlan,
       brm_distribution_type, rk_logdensity_problem, rk_sampler_query, rk_restore_draws
export BRMDescriptor, BRMRKDescriptor, BRMInput, BRMOutput, BRMOperation, BRMHighlight,
       BRMHighlightSpec, BRMSubmodel, brm_highlight
export brm_model_view
export brm_formula_calls, brm_formula_violation, BRMFormulaViolation
export BRMDescription, BRMDescriptionComponent, BRMDescriptionContext,
       BRMDescriptionFragment, BRMDescriptionReference, BRMPriorDescription,
       BRMDescriptionCoverage, brm_description, brm_describe_component,
       brm_description_components, brm_description_markdown
export brm_description_math, brm_description_symbol
export brm_description_binding, brm_description_prior
export brm_description_record
export brm_description_prior_anchor, brm_description_prior_references
export BRMDescriptionTexts, description_texts, brm_description_texts
export brm_descriptor, brm_output, brm_outputs, brm_output_coordinates,
       brm_population_effect_coordinates, brm_population_effect_draws, brm_term_coordinates,
       brm_length_scale_floor,
       brm_ranef_sd_coordinates, brm_ranef_draws,
       brm_multigroup_coherence, brm_multigroup_field,
       BRMCoordinatePair, BRMCoordinateTransport, BRMCoordinateTransportError,
       brm_coordinate_transport,
       brm_rk_to_stan, brm_stan_to_rk, brm_check_coordinate_transport,
       brm_backend_agreement,
       brm_rk_point_to_stan, brm_stan_point_to_rk, brm_stan_gradient_to_rk,
       brm_stan_logdensity_to_rk,
       brm_start,
       BRMNLMEView, BRMNLMEViewError, brm_nlme_view,
       BRMNLMEJointMap, brm_nlme_joint_map, brm_nlme_joint_start,
       brm_nlme_joint_values, brm_nlme_start, brm_nlme_estimates, brm_nlme_fit,
       BRMNLMEUnitProblem, brm_nlme_unit_problem, brm_nlme_unit_eta, brm_nlme_draws,
       brm_svi_fit, MeanFieldGlobal, LowRankGlobal, LearnedCentering, LinearCoupling,
       brm_svi_centeredness,
       brm_two_stage_fit,
       BRMNLMEConditionalProblem, brm_nlme_conditional_problem,
       brm_nlme_conditional_point,
       brm_hyperparameters, BRMFixedHyperProblem, brm_fixed_hyper_problem,
       brm_fixed_hyper_point, brm_fixed_hyper_fit,
       BRMNLMEModel, brm_nlme_model, brm_nlme_loglikelihood,
       brm_nlme_loglikelihood_and_gradient, brm_nlme_loglikelihoods,
       brm_nlme_loglikelihoods_and_gradients,
       BRMLaplaceProblem, BRMStructuredLaplaceProblem, BRMSparseLaplaceProblem,
       brm_laplace_problem, brm_laplace_mode, brm_laplace_plan, BRMLaplacePlan,
       brm_ladder_fit, brm_laplace_integration,
       brm_laplace_draws,
       brm_operation, brm_execute, brm_columns, required_brm_inputs
export brm_transform_constants

# Accessor helpers for column types — used unqualified by html renderers,
# sbimpl dispatch logic, and downstream extension hooks.
export name, getf, getargs, getkwargs, getop

# Macro plumbing + compiled-output accessors used by downstream code
# (web-macro's Formula struct, downstream direct pipeline calls).
export parse!, _brm, stan_data,
       transpiles, compiles,
       reprocess, restan_data, generative_plan

# Post-fit prediction — the population-level ("nore") and transported
# ("recov") modes, plus the random-effect block description both stand on.
export RanefBlock, ranef_blocks, ranef_coordinates,
       population_draws, population_model, prune_responses, transport_draws, term_draws,
       parameter_draws, hsgp_population_curve
export AbstractAdaptiveCenteringBlock, AdaptiveCenteringBlock,
       R2D2AdaptiveCenteringBlock, adaptive_centering_blocks,
       adaptive_centering_problem, adaptive_centering_controls,
       adaptive_centering_cells,
       adaptive_centering_frame,
       adaptive_centering_log_scale,
       adaptive_centering_scale_table,
       select_hsgp_centeredness,
       select_ranef_centeredness
export brm_output_draws, brm_predictive_draws, brm_response_rows, hsgp_coordinate_draws, hsgp_transform_draws, hsgp_boundary_check
export brm_output_tree, brm_ranef_tree, brm_predictive_tree, brm_conditional_tree, rk_draw_tree
export BRMPowerscaleSensitivity, brm_powerscale_sensitivity, brm_powerscale_inputs
export brm_prediction_grid, brm_conditional_draws, brm_contrast_draws,
       brm_slope_draws, brm_summarize_draws
export brm_posteriorplot, brm_ppcplot, brm_pairplot,
       brm_centerednessplot, brm_centering_lossplot, brm_gradientplot,
       brm_predictionsplot, brm_comparisonsplot, brm_slopesplot

# Introspection -- model-shape questions answered without re-walking
# the operations dict.
export outcomes, linear_predictor_op, linear_predictors, predictors,
       grouping_factors, column_data, data_columns, dependencies,
       hierarchical_outcomes,
       linear_predictor_args, data_args, primary_lp, popcoefnames, effect_priors,
       ranef_effect_priors, r2d2_priors, term_priors, ranefcoefnames,
       priors_of, structure_of, brm_source,
       BRMDocumentation, brm_documentation, brm_documentation_markdown

# Extension API. Downstream packages add their own formula terms by
# defining methods on `_sb_submodel_rhs!` (SBBRMI) and `_rk_submodel_rhs!`
# (RKBRMI), and their own callables through `_rk_callable_source!`.
export _sb_submodel_rhs!, _rk_submodel_rhs!, _rk_callable_source!
export _sb_term_group_block, _sb_emit_group_block_term!

# BRM's SLIC submodels (`popefs`, `ranef_intercept`, `_sb_hsgp`, …) are the
# StanBlocks extension's values, no longer BRM exports: a consumer building its
# own `StanBlocks.SlicModel` from one reads it with `brm_stan_submodel(name)`,
# and SBBRMI qualifies the ones its emitted bodies call. The Stan functions
# below stay exported for models whose cells call them.
export brm_stan_submodel
export brm_scatter_margins,
       brm_col_variances, brm_r2d2_scale, brm_cat_variances, brm_member_effects,
       multi_membership_intercept, multi_membership_correlated,
       brm_exp_quad_cov, brm_hsgp_sqrt_spd, brm_hsgp_log_sqrt_spd, brm_hsgp_multigroup_weights,
       brm_hsgp_multigroup_coordinate_weights, brm_multigroup_coordinate_grid,
       brm_hsgp_multigroup_inducing_weights, brm_multigroup_inducing_resolution,
       brm_hsgp_scale_fraction, brm_hsgp_remaining_scale_fraction,
       brm_hsgp_centered_log_scale, brm_hsgp_remaining_log_scale,
       brm_hsgp_basis_1d,
       brm_hsgp_orthogonalize_linear, brm_hsgp_center_columns,
       brm_hsgp_by_hyper_sqrt_spd, brm_hsgp_by_level_rows,
       brm_periodic_cov, brm_hsgp_periodic_sqrt_spd,
       brm_hsgp_space_periodic_rows,
       mi_merge,
       zero_inflated_poisson, zero_inflated_poisson_lpmf,
       zero_inflated_poisson_lpmfs, zero_inflated_poisson_rng,
       hurdle_poisson, hurdle_poisson_lpmf,
       hurdle_poisson_lpmfs, hurdle_poisson_rng,
       brm_von_mises, brm_von_mises_lpdf,
       brm_von_mises_lpdfs, brm_von_mises_rng,
       brm_inverse_gaussian, brm_inverse_gaussian_lpdf,
       brm_inverse_gaussian_lpdfs, brm_inverse_gaussian_rng,
       brm_joint_mean_rows, brm_joint_column, brm_joint_observed,
       brm_joint_observed_lpdf, brm_joint_observed_lpdfs, brm_joint_observed_rng,
       brm_mixture_rows_int,
       sb_group_clamped_demo

# Cache reusable syntax planning and source emission, without constructing a
# model or running an application workload during package loading.
include("precompile.jl")

end # module
