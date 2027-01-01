"""
    BRMDescriptionTexts

Every text a model description writes itself: its prose sentences, the
meanings of the notation it introduces, the words inside its LaTeX, its
coverage-gap messages and the Markdown scaffold of
[`brm_description_markdown`](@ref). Build one with [`description_texts`](@ref)
and pass it as `texts=` to [`brm_description`](@ref); the description keeps it
and its Markdown follows it. Labels, units, symbols and hook prose are supplied
by the caller and are never translated.

A word in braces is a placeholder the description fills in, such as `{owner}`
or `{n_groups}`. Braces directly after a letter, `\\`, `_` or `^` are LaTeX,
not placeholders, so `\\textit{x}` and `a_{k}` stay literal. The texts named
`math_*` are LaTeX inserted into an equation.

[`brm_description`](@ref) adds how that description writes a number (`digits`)
and the names BRM generated for the groups of a record collection
([`brm_collections`](@ref)).
"""
struct BRMDescriptionTexts
    locale::Symbol
    texts::NamedTuple
    digits::Union{Nothing,Int}
    names::Union{Nothing,Dict{Symbol,Symbol}}
end
BRMDescriptionTexts(locale, texts) = BRMDescriptionTexts(locale, texts, _BRMD_DIGITS, nothing)
const _BRMD_DIGITS = 4
function _brmd_written_with(t::BRMDescriptionTexts, digits, names)
    isnothing(digits) || digits isa Integer && digits >= 1 || throw(ArgumentError(
        "brm_description: `digits` is a positive number of significant digits, or `nothing` for all; got $(repr(digits))"))
    BRMDescriptionTexts(t.locale, t.texts, digits, isempty(names) ? nothing : names)
end

const _BRMD_TEXT_LOCALES = (
    en = (
        # Words inside the LaTeX of equations.
        math_improper = "improper",
        math_no_density = "(no additional density)",
        math_scale = "scale",
        math_rate = "rate",
        math_shape_scale = "shape,scale",
        math_shape_rate = "shape,rate",
        math_log_sd = "log\\,SD",
        math_mean_dispersion = "mean,dispersion",
        math_trials_mean_precision = "trials,mean,precision",
        math_on = "on",
        math_continuous = "(continuous)",
        math_integer = "(integer)",
        math_shape = "shape",
        math_matrix = "matrix",
        math_reshape = "reshape",
        math_column_major = "col",
        math_row_major = "row",
        math_order = "order",
        math_select = "select",
        math_scalar_vector = "scalar/vector",
        math_null = "null",
        math_penalized = "pen",
        math_used = "used",
        math_raw = "raw",
        math_correlation = "corr",
        math_column = "column",
        math_icar_edges = "edges",
        math_icar_sum_to_zero = "soft sum-to-zero per component",
        math_total_row = "\\mathbf a_{k}^{\\mathsf T}\\text{ is row }k\\text{ of }A",
        # Distribution laws.
        law_normal_sd = "Gaussian distribution; the second argument is the residual standard deviation.",
        law_standard_normal = "Standard Gaussian distribution.",
        law_icar = "Intrinsic CAR field over the declared neighbour pairs: the pairwise-difference density with one soft sum-to-zero per connected component.",
        law_gmrf_multiresolution = "Independent stationary OU innovation paths, each with channel covariance Ω=LLᵀ and exact transitions across its retained time gaps. This normalized latent law depends on the temporal length and L; the spatial length enters the deterministic read weights.",
        law_gmrf_vecchia = "Normalized joint Gaussian law on the read positions and times × channels: a product of Gaussian conditionals, each on a bounded set of earlier reads, under the exact Matérn × OU correlation; its normalization depends on both lengths and on L.",
        law_gmrf = "Normalized joint Gaussian law on mesh vertices × channels × fitted times. Spatial Matérn precision, channel correlation Ω=LLᵀ, and exact stationary OU transitions determine its covariance; the normalization depends on both lengths and on L.",
        law_improper_flat = "Unpenalized coefficient with an improper flat prior (constant log density).",
        law_allocation_only = "This declaration allocates latent coordinates with constant log density; the separately declared joint model supplies their substantive density.",
        law_exponential_rate = "Exponential distribution parameterized by rate; its mean/scale is the reciprocal of that rate.",
        law_exponential_scale = "Exponential distribution parameterized by scale (its mean), not rate.",
        law_gamma_rate = "Gamma distribution parameterized by shape and rate.",
        law_gamma_scale = "Gamma distribution parameterized by shape and scale.",
        law_lognormal_sd = "Lognormal distribution; location and standard deviation are on the log scale.",
        law_student_t_standard = "Standard Student-t distribution with the declared degrees of freedom, zero location and unit scale.",
        law_student_t_location_scale = "Student-t distribution with degrees of freedom, location and scale in that order; scale is not its standard deviation.",
        law_affine = "Affine location-scale distribution of the declared base family.",
        law_mvnormal_cholesky = "Multivariate Gaussian distribution; the second argument is the lower covariance Cholesky factor, whose product with its transpose gives the covariance.",
        law_negative_binomial_mean = "Negative binomial distribution with mean μ and dispersion φ (first and second argument): its variance is μ + μ²/φ.",
        law_beta_binomial_mean_precision = "Beta-binomial count with n trials, mean success probability p and precision φ (first, second and third argument). The beta mixing distribution has shapes pφ and (1−p)φ; the count mean is np and its variance is np(1−p)(n+φ)/(1+φ).",
        law_exact_total = "Exact-total density: group totals are Gaussian around the absorbed population part, with that population part integrated out under its declared prior.",
        law_declared = "{law} distribution with the declared arguments.",
        # Built-in calls.
        shape_vector = "The shape vector lists the size of each declared array axis; indexing it selects that axis's extent.",
        vector_conversion = "Vector conversion preserves values; a matrix is flattened in column-major order, a row vector becomes a column vector, and a vector is unchanged.",
        matrix_reshape = "Reshaping fills a matrix with the given row and column counts from the vector's entries, column by column.",
        matrix_conversion = "Matrix conversion preserves entries. With explicit row and column counts, filling is column-major by default; an optional fourth argument selects row-major order when zero and column-major order otherwise. A single matrix or two-dimensional array retains its indexing; a single vector retains its row/column orientation.",
        matrix_replication = "Matrix replication fills every cell with its scalar argument when row and column counts are supplied. With one replication count, a column vector is repeated as columns and a row vector as rows.",
        matrix_power = "The matrix power with exponent k is the matrix product of k copies of the square matrix; it does not raise each entry to that power.",
        matrix_exponential = "The matrix exponential of a square matrix M is the series I + M + M²/2! + …, with matrix powers; it does not exponentiate each entry.",
        matrix_product = "This product is the matrix product of its factors; it does not multiply entry by entry.",
        transposition = "Transposition exchanges row and column axes. For the real-valued model quantities, adjoint and transpose have the same values.",
        range_grid = "The range is the declared arithmetic grid: start plus successive multiples of its step. Without an explicit step or length its step is one; a supplied length determines the number of elements. A stop is reached only when it lies on that grid.",
        constant = "`{owner}` is computed once from whole data columns when the model is built, as `{expression}`.",
        constant_fitted = "`{owner}` is computed once from whole data columns when the model is built, as `{expression}`. Its fitted value is {value}; replay keeps it.",
        colon_range = "The colon range uses the declared start and stop with unit step, or the explicit middle step in its three-argument form; it includes the stop only when reached.",
        extremum = "The declared {op} selects the extremum of its vector argument or scalar arguments.",
        concatenation = "Concatenation lays its arguments end to end, in order, as one vector; a scalar argument contributes one element.",
        vector_prior = "Each coordinate of this vector independently follows the same separately described prior; the density is their product.",
        family_by = "The family of this law is chosen by integer data, its first argument: where the code is k, the value follows the k-th of the separately described laws that follow, in the order written. A code with one entry per element chooses for each element; one integer chooses for all of them.",
        cell_shares_coordinates = "The K − 1 coordinates of a cell latent with a given total, one block per cell: the positive values summing to the total, with the cell's stated law at those values and the change of variables.",
        cell_simplex_coordinates = "The K − 1 coordinates of a Dirichlet cell latent, one block per cell: the simplex softmax(sum_to_zero_constrain(y)), with the cell's stated Dirichlet law at it and the change of variables.",
        cell_stick_simplex_coordinates = "The K − 1 stick coordinates of a Dirichlet cell latent whose concentration the model samples, one block per cell: stick k holds the fraction V_k of what the sticks before it left, with logit(V_k) = log σ(s_k) / a_k − log σ(−s_k) / b_k and b_k the sum of the later concentrations, under the cell's stated Dirichlet law with the change of variables.",
        matrix_prior = "Each entry of this matrix independently follows the same separately described prior; the density is their product.",
        matrix_rows_prior = "Each row of this matrix independently follows the same separately described vector prior; the density is their product.",
        matrix_cols_prior = "Each column of this matrix independently follows the same separately described vector prior; the density is their product.",
        matrix_slices = "`eachrow` and `eachcol` read a matrix as its rows or columns, one vector per row or column.",
        hidden_markov = "The sequence is observed through a hidden state that moves as a Markov chain over the states: the first state has the probabilities of the first argument, a move from state i to state j has the probability in row i, column j of the second, and each step's observation follows its state's law from the third. The density sums over every state path (the forward algorithm).",
        hidden_markov_log_weights = "The sequence is observed through a hidden state that moves as a Markov chain over the states: the first argument holds the logarithms of the first state's weights, row i, column j of the second the logarithm of the weight of a move from state i to state j, and each step's observation follows its state's law from the third. The density sums over every state path (the forward algorithm).",
        coordinatewise_prior = "This vector prior is a product of independent per-coordinate priors. Each coordinate's actual family, arguments and bounds form a separately described component; the density applies on the declared support.",
        multi_membership = "Multi-membership effects use one pooled fitted group-level set across {groups}.",
        multi_membership_normalized = "Each row sums its membership-specific group deviations with row-normalized weights.",
        multi_membership_unscaled = "Each row sums its membership-specific group deviations with unscaled weights.",
        multi_membership_weights = "Declared weight inputs: {weights}.",
        equal_weights = "equal weights",
        multi_membership_absent = "A missing group label marks an absent membership, whose weight is zero.",
        multi_membership_present = "M_j counts the memberships present in row j.",
        affine_density = "For positive scale s, the affine outcome is location + sZ with Z drawn from the declared base distribution; the density includes the 1/s Jacobian.",
        affine_student_t = "For a Student-t base, s is the Student-t scale; its SD is s√(ν/(ν−2)) when ν>2, and no finite variance exists when ν≤2.",
        truncation = "Truncation conditions the declared base distribution on its bounds. F is its CDF; F(L⁻) is the left limit, which preserves inclusive discrete bounds.",
        censoring = "Censoring contributes tail probability at a finite reported boundary and the base density or mass for exact interior values. F is the base CDF; its left limit handles discrete upper boundaries.",
        interval_censored_predictor = "Predictor values at the declared upper detection limit are latent within their bounds; values above the limit remain exact. The latent distribution and bounds are in the effective prior inventory.",
        interval_censored_response = "The observed response is the lower interval endpoint. Continuous intervals contribute F(U)−F(L); integer intervals include both endpoints and contribute F(U)−F(L−1). F is the declared base CDF.",
        interval_censored_cell = "The latent base-family value is known only to lie in the interval (L, U]; the observed value carries the statement and does not enter the likelihood. Continuous and integer families both contribute F(U)−F(L), where F is the base CDF.",
        analytic_weights = "Analytic weights modify Gaussian precision: the residual SD for row j is σ divided by √wⱼ. This includes the Gaussian normalization for that adjusted SD.",
        observation_weights = "Each declared observation weight multiplies its pointwise log likelihood; weights do not replace the response distribution.",
        imputation_split = "The imputation split uses scalar distribution parameters unchanged and selects the missing-row indices from vector parameters.",
        kernel_input_meaning = "Cell input `{name}` for kernel `{owner}`.",
        kernel_input = "Cell input `{name}` is \${symbol}\$; its binding is defined separately.",
        kernel_mapping = "The kernel mapping K for `{owner}` runs once per declared group; gⱼ selects the group of output row j. Its arguments preserve their row or event axes. The cell input bindings follow, with separate defining relations. Its scientific calls and cell statements are covered separately.",
        plate_cell = "The statements of the `@plate` cell `{owner}` below hold for each entry \${index}\$ of `{anchor}`.",
        plate_cell_axis = "The statements of the `@plate` cell `{owner}` below hold for each index \${index}\$ along the first axis of `{anchor}`.",
        plate_cell_groups = "The statements of the `@plate` cell `{owner}` below hold for each group \${index}\$ of `{group}`, whose rows are \${rows}\$.",
        plate_cell_groups_ordered = "The statements of the `@plate` cell `{owner}` below hold for each group \${index}\$ of `{group}`, whose rows are \${rows}\$, in increasing `{order}`.",
        plate_rows = "`{name} = groups({group} => {cells})` gives entry \${index}\$ the rows \${rows}\$ whose `{group}` equals entry \${index}\$ of `{cells}`.",
        plate_rows_ordered = "`{name} = groups({group} => {cells}; order = {order})` gives entry \${index}\$ the rows \${rows}\$ whose `{group}` equals entry \${index}\$ of `{cells}`, in increasing `{order}`.",
        plate_positions = "`indexin(a, b)` holds, for each entry of `a`, its position in `b`.",
        plate_positions_zero = "`indexin(a, b)` holds, for each entry of `a`, its position in `b`; `something(…, 0)` holds 0 where an entry has none.",
        collection_members = "Model for {keys} in `{collection}`.",
        cell_latent = "`{name}` is a latent quantity of the cell `{owner}`.",
        additive_proportional_error = "The observation SD combines additive and proportional error in quadrature; the proportional term scales the declared location, row by row.",
        thin_plate_spline = "A thin-plate spline uses the fitted basis and penalized coefficients, with a separately declared smoothing scale.",
        tensor_smooth = "The tensor smooth combines the two fitted marginal bases; its rr, rn and nr penalty blocks have independent smoothing scales.",
        gaussian_process = "The Gaussian process uses covariance `{covariance}`. Here τ is its marginal SD, ℓ is its length scale, and x denotes its declared axes: {axes}. Their effective priors are listed separately.",
        hilbert_space_process = "The Hilbert-space approximation to a Gaussian process uses covariance `{covariance}`. Here τ is its marginal SD, ℓ is its length scale, and x denotes its declared axes: {axes}. Their effective priors are listed separately.",
        isotropic_length_scale = "All axes share the isotropic length scale.",
        anisotropic_length_scale = "Each axis has its own anisotropic length scale.",
        periodic_harmonics = "Iₖ is the modified Bessel function. The constant harmonic is omitted; the formula intercept supplies that direction.",
        chosen_covariance = "The covariance is the one of {kernels} that the data value {code} selects by its position in that list; one compiled program serves every value of {code}.",
        approximation_domain = "On the axis {axis}, the approximation domain has center c = {center} and half-width L = {half_width}, with {size} sine functions.",
        approximation_domain_center = "The center is rounded to the same decimal place as the half-width.",
        approximation_basis_size = "The basis has M = {size} functions: one for each combination of the axes' sine functions.",
        periodic_basis_size = "The sum has M = {size} harmonics.",
        masked_rows = "Only the rows that {column} marks carry this term. It is zero on every other row, and a domain derived from the data uses the marked rows alone.",
        anchored_process = "The term is f(x) − f(x₀), the difference from its value at the anchor x₀ = {value}, so it is zero there.",
        gathered_rows = "The basis and any projection are fitted on the rows of the axes. Each output row then reads the field at the axis row whose position {column} gives.",
        multiplied_rows = "On each output row, the field is multiplied by {column}.",
        clamped_extrapolation = "Outside the fitted data range, a prediction holds the curve at its value at the nearest end of that range.",
        space_periodic_process = "The field is the product of two Gaussian-process parts: a Hilbert-space approximation with covariance `exp_quad` over the spatial axes x = ({axes}), and a periodic kernel with period {period} over {axis}. Here τ is the marginal SD of the field, ℓ₁ is the length scale the spatial axes share, and ℓ₂ is the length scale of the periodic kernel. Their effective priors are listed separately.",
        space_periodic_harmonics = "The periodic part has H = {size} harmonics; Iₕ is the modified Bessel function. The constant harmonic is omitted, so the field averages to zero over a full period at every location.",
        grouped_basis_weights = "Basis weights are separate for each fitted group. Shared length-scale and SD priors remain shared unless explicitly modeled through group hyperpredictors.",
        level_correlated_basis_weights = "The groups' basis weights are correlated across groups by the level correlation `{correlation}`: each basis function's weights of the fitted groups have that correlation, the same at every frequency (intrinsic coregionalisation).",
        multigroup_basis_weights = "The groups' basis weights are correlated across groups by the multigroup coherence of the level correlation `{correlation}` and the Gram scale `{tau}`: a basis frequency ω correlates the fitted groups by exp(-(ρω)²/2 · D2) with D2 = 2 `{tau}` (1 - `{correlation}`), so groups share their slow components more than their fast ones; on one axis the lag-0 correlation of two groups is (1 + D2)^(-1/2).",
        multigroup_coordinate_basis_weights = "The groups' basis weights are correlated across groups by the multigroup coherence over the groups' coordinates {coordinates} with the spatial scale `{lambda}`: a basis frequency ω correlates two groups at distance d by exp(-d²/(2r²)), with the spatial range r = `{lambda}`/(ρω), so groups share their slow components over longer distances than their fast ones.",
        multigroup_coordinate_inducing = "Each frequency's correlation is approximated by inducing points on a grid of {k} points per axis, spaced √(h₀² + (r/1.5)²) with the base spacing h₀ the coordinates' extent on that axis divided by {k} - 1, rescaled to a unit diagonal. The grid resolves ranges down to r₀, 1.25 times the largest base spacing; while `{lambda}` stays at least 2√(ln 100) r₀, a frequency with a shorter range has less than 1/100 of the zero-frequency spectral amplitude.",
        multigroup_coordinate_hsgp = "Each frequency's correlation is approximated by a Hilbert-space basis of {k} sine functions per axis over a box of half-width √(L₀² + (3.2r)²), with L₀ {c} times the coordinates' half-extent on that axis, rescaled to a unit diagonal. The basis resolves ranges down to r₀, its length-scale floor on the box of half-width L₀; while `{lambda}` stays at least 2√(ln 100) r₀, a frequency with a shorter range has less than 1/100 of the zero-frequency spectral amplitude.",
        multigroup_coordinate_positions = "Each frequency's correlation is approximated by the predictive process of inducing points at the positions {positions}, rescaled to a unit diagonal. They are taken to resolve ranges down to r₀, 1.25 spacings of a grid of as many points over the coordinates' extent; while `{lambda}` stays at least 2√(ln 100) r₀, a frequency with a shorter range has less than 1/100 of the zero-frequency spectral amplitude.",
        multigroup_coordinate_own_lambda = "The spatial scale λ is the term's own parameter, with a log-normal prior centred on the coordinates' largest extent (standard deviation 1 on the log scale) and bounded below at 2√(ln 100) r₀, so every frequency the approximation cannot resolve keeps less than 1/100 of the zero-frequency amplitude.",
        orthogonal_projection = "The declared linear projection removes intercept and linear-axis directions. At a constant axis, only the intercept direction is removed.",
        intercept_projection = "The declared projection removes the intercept direction: every basis column is centered over the fitted rows, so the term sums to zero over them.",
        group_projection = "The basis is projected off the joint span of the declared grouping indicators. The field sums to zero within every fitted level of every factor, including in an unbalanced table. Prediction reuses the fitted projection coefficients.",
        orthogonal_projection_by_group = "The declared linear projection removes intercept and linear-axis directions within each group, fitted on that group's rows. Where a group's axis is constant, only its intercept direction is removed.",
        intercept_projection_by_group = "The declared projection removes the intercept direction within each group: every basis column is centered over each group's fitted rows, so each group's term sums to zero over its rows.",
        partial_centering = "Declared partial centering changes the sampled coordinates while preserving these model-scale spectral weights; the actual coordinate priors are in the effective inventory.",
        measurement_error = "Measurement error is modeled with a latent covariate and the declared measurement standard deviation; the latent prior is listed separately.",
        fresh_completion = "The selected completion declaration supplies fresh conditional draws for every prediction row.",
        missing_entries = "Missing entries are inferred from the declared joint model; observed entries remain conditioned data. No deterministic substitution is implied.",
        flat_shares = "The share coordinates of the grouped missing entries carry no density of their own: the observed group residuals carry the declared law at those entries, conditioned on each group's sum.",
        missing_entries_totals = "Missing entries are inferred from the declared model; observed entries remain conditioned data. Within each listed group the entries sum to the group's known total: the missing ones are the total less the observed ones, split in shares, and their law is the declared one conditioned on that sum.",
        covariance_factor = "The covariance factor combines positive marginal SDs with an LKJ correlation Cholesky factor. Their actual scale and correlation priors are in the effective inventory; the covariance is the factor times its transpose.",
        covariance_scales_meaning = "Positive marginal SD vector for covariance factor `{owner}`.",
        covariance_correlation_meaning = "Lower Cholesky correlation factor for `{owner}`.",
        joint_column = "The column selects its declared coordinate from each row-major joint response: coordinate (row−1) × block width + column.",
        joint_column_draw = "Each selected coordinate is a fresh conditional prediction draw.",
        joint_column_missing = "Observed coordinates stay fixed and missing coordinates are the joint model's latent values.",
        monotonic = "The ordered predictor uses cumulative simplex shares over the fitted level order. `mo` has a sampled population coefficient; `mo1` adds the unit-amplitude contrast directly. Simplex priors are listed separately.",
        autoregressive = "The AR(1) state is added through a sampled population coefficient. Its persistence is tanh of a standard Gaussian parameter; innovations are standard Gaussian.",
        damped_walk = "The grouped damped walk uses the declared fitted correlation factor L. Its initial state has stationary covariance σ²LLᵀ, and its subsequent innovations preserve that covariance.",
        damped_walk_independent = "The grouped damped walk has independent levels. Each level's initial state has stationary variance σ², and its subsequent innovations preserve that variance.",
        random_walk = "A random walk adds innovations on the declared ordered time axis.",
        random_walk_second_order = "A second-order random walk starts at zero with an innovation as its first increment; each later innovation is a second difference on the declared ordered time axis.",
        random_walk_sum_to_zero = "An intrinsic random walk on the declared ordered time axis: its differences of the stated order are innovations, and a soft sum-to-zero over its values identifies its level, so the formula intercept is the mean level. A second-order walk's linear trend has a flat prior.",
        space_time_gmrf_multiresolution = "The space-time field reads a sparse, normalized spatial basis of shared stationary OU paths. The basis approximates an isotropic Matérn field with smoothness ν=1 using spatial nearest-neighbour conditionals and bounded multiresolution inverse factors. The temporal exponential covariance is exact at all fitted read times, including irregular support and gaps; Ω is the declared channel correlation (identity by default). Unit row norms give exact marginal SD σ. Each innovation retains only its readers’ times. The practical spatial range is ρ=2ℓ_s. Spatial accuracy must be checked on the read support; increasing the rank does not guarantee monotone pointwise improvement. Hyperparameter priors are listed separately.",
        space_time_gmrf_vecchia = "The space-time field has one state per channel at each read position and time, with no mesh. Its law is a nearest-neighbour (Vecchia) sparse-precision approximation of an isotropic Matérn field with smoothness ν=1, stationary OU correlation in time, and Ω the declared channel correlation (identity by default). Each read conditions on a data-chosen bounded set N(i) of earlier reads: nearby positions at its own time, the previous read of those positions and of its own, and otherwise the nearest latest earlier reads. Correlations are exact within each conditioning set; the joint covariance approximates the exact one through N(i), including its temporal factor on irregular read support. The practical spatial range is ρ=2ℓ_s. Hyperparameter priors are listed separately.",
        space_time_gmrf = "The space-time field uses a triangular finite-element mesh with lumped mass C, stiffness G and natural Neumann boundaries, approximating an isotropic Matérn field with smoothness ν=1. Time follows stationary OU transitions over the actual gaps, and Ω is the declared channel correlation (identity by default). Each row reads three barycentric vertex weights at its fitted time and channel. The SD σ is the nominal continuum marginal SD; mesh resolution and boundaries affect the finite-mesh variance. The practical spatial range is ρ=2ℓ_s. Hyperparameter priors are listed separately.",
        spatial_gmrf = "The spatial field has no time axis. It uses a triangular finite-element mesh with lumped mass C, stiffness G and natural Neumann boundaries, approximating an isotropic Matérn field with smoothness ν=1. Each row reads three barycentric vertex weights. The SD σ is the nominal continuum marginal SD; mesh resolution and boundaries affect the finite-mesh variance. The practical spatial range is ρ=2ℓ_s. Hyperparameter priors are listed separately.",
        spatial_gmrf_vecchia = "The spatial field has no time axis and one state at each read position, with no mesh. Its law is a nearest-neighbour (Vecchia) sparse-precision approximation of an isotropic Matérn field with smoothness ν=1. Each read conditions on a data-chosen bounded set N(i) of nearby earlier positions. Correlations are exact within each conditioning set; the joint covariance approximates the exact one through N(i). The practical spatial range is ρ=2ℓ_s. Hyperparameter priors are listed separately.",
        spatial_gmrf_multiresolution = "The spatial field has no time axis. It reads a sparse, normalized spatial basis of independent standard normal innovations. The basis approximates an isotropic Matérn field with smoothness ν=1 using spatial nearest-neighbour conditionals and bounded multiresolution inverse factors. Unit row norms give exact marginal SD σ. The practical spatial range is ρ=2ℓ_s. Spatial accuracy must be checked on the read support; increasing the rank does not guarantee monotone pointwise improvement. Hyperparameter priors are listed separately.",
        areal_effect = "The areal effect is indexed by each row's area. Its intrinsic CAR field φ has the pairwise-difference density over the declared neighbour pairs (i ~ j) and one soft sum-to-zero per connected component of areas with neighbours.",
        areal_bym2 = "BYM2 mixes φ with independent standard-normal area noise θ; ρ is the spatially structured share of the variance and s_c the fitted scaling factor of component c, so σ is a marginal SD. An area without neighbours keeps only σθ.",
        areal_icar_isolated = "An area without neighbours has no spatial effect.",
        areal_icar_scaled = "Each area's φ is divided by √s_c, with s_c the fitted scaling factor of its connected component, so σ is a marginal SD; an area without neighbours has its own standard-normal effect σθ.",
        differenced_autoregressive = "The first differences follow AR(1); the formula intercept supplies the initial level, and the integrated trajectory has no additional population coefficient.",
        # Declarations.
        submodel_output = "`{owner}` is the returned value of its included scientific submodel, whose internal parameters and calls are described separately.",
        assignment = "`{owner}` is a deterministic assignment of its declared arguments.",
        predictor = "`{owner}` combines the declared population, group and structured terms.",
        population_intercept = "It includes a population intercept.",
        no_population_intercept = "It has no population intercept.",
        factor_levels = "The sum for `{name}` runs over all levels {levels}.",
        factor_levels_reference = "The sum for `{name}` runs over levels {levels}. The reference level is {reference}.",
        prepared_column_meaning = "Prepared `{kind}` design column `{column}` for predictor `{owner}`, with its fitted constants defined separately.",
        centering_constant_meaning = "Fitted centering constant for `{column}` in `{owner}`.",
        scaling_constant_meaning = "Fitted scaling constant for `{column}` in `{owner}`.",
        observation_conditioned = "`{owner}` contributes an observation likelihood.",
        observation_held_out = "`{owner}` is held out: its density does not contribute to this fit.",
        observation_latent_parameter = "`{owner}` is an unobserved sampled parameter. Its declared conditional density contributes to the joint model and is included in the effective prior inventory.",
        observation_covariate_draw = "`{owner}` is redrawn for every prediction row from its declared conditional distribution, using the retained model parameters.",
        observation_partially_observed = "`{owner}` is partially observed: {observed} entries remain fixed data and {missing} missing entries are latent coordinates. The declared family supplies their joint density; the entire completed vector is not an unconditioned draw.",
        observation_unconditioned = "`{owner}` is unconditioned and is generated from the declared model.",
        intermediate_expression_meaning = "Intermediate expression; its exact defining relation is listed separately.",
        # Random effects and exact totals.
        group_deviations = "Group deviations for `{group}` have {n_terms} margin(s) across {n_groups} fitted levels.",
        shared_covariance_block = "The declared ID shares one covariance block across its predictors.",
        independent_covariance_block = "This block is independent of separately declared blocks.",
        correlated_margins = "Its margins are correlated.",
        uncorrelated_margins = "It has no estimated correlation.",
        known_correlation = "Its correlation is not estimated: it is held at a known matrix.",
        identity_correlation = "Its correlation is held at the identity: its margins are independent.",
        stratified_covariance = "Covariance factors are separate for each declared stratum; s(i) is the fitted group-to-stratum map.",
        level_correlated_groups = "Its levels are correlated with each other by the level correlation `{correlation}`: each margin's deviations of the fitted levels have that correlation, while every level keeps the block's covariance.",
        exact_total_deviations = "These deviations are not sampled directly: the fit samples the exact group totals of `{owner}`, described separately, and recovers the deviations in generated quantities.",
        student_t_deviations = "Its deviations are multivariate Student-t with {nu} degrees of freedom: each level's Gaussian deviation vector is scaled by the square root of one inverse-gamma mixing weight shared by all of that level's margins, so the scale matrix is the Gaussian covariance and outlying levels are outlying in every margin at once.",
        covariance_block_meaning = "Covariance block {index}; ordered margins: {margins}.",
        exact_total_effect = "`{owner}` samples its `{group}` group totals directly as exact total coefficients. The total of column k for group i is the population part (Aβ)ₖ plus the deviation of that column's random-effect block. The absorbed population coefficients β ({columns}) keep their declared priors from the effective inventory and are integrated out exactly: the totals carry the marginal density and the posterior of totals and SDs is that of the conventional parameterization. β is recovered from its exact conditional Gaussian in generated quantities; m and q are the prior locations and precisions of β.",
        student_t_scale_mixture = "Student-t population priors use their exact Gaussian scale-mixture representation: coefficient a has precision qₐλₐ with λₐ ~ Gamma(νₐ/2, νₐ/2), inventoried separately; coefficients without a mixture have λₐ = 1.",
        zero_precision = "A coefficient with zero prior precision has an improper flat prior and is integrated against constant density.",
        group_level_predictor = "{columns} is a group-level predictor: constant within each `{group}` level, or a random slope column times a per-level value. Group i's population part is (A(wᵢ∘β))ₖ, where wᵢ holds 1 for a coefficient matched to a random column and level i's value of each group-level column; W stacks the wᵢ.",
        group_level_predictors = "{columns} are group-level predictors: constant within each `{group}` level, or a random slope column times a per-level value. Group i's population part is (A(wᵢ∘β))ₖ, where wᵢ holds 1 for a coefficient matched to a random column and level i's value of each group-level column; W stacks the wᵢ.",
        # R2D2 allocations.
        r2_meaning = "Explained fraction of the whole-predictor total variance.",
        simplex_shares_meaning = "Simplex shares of the explained whole-predictor variance.",
        total_scale_meaning = "Whole-predictor total latent scale.",
        budget_r2_meaning = "R² for this shared-block allocation budget, measured against its margin reference scales.",
        budget_simplex_meaning = "One simplex over the margins and any included population/contrast components of this budget.",
        derived_block_scales = "The marginal SDs of this covariance block are derived from the declared R2D2 allocation in margin order {margins}; they do not receive an independent sampled-scale prior. Correlations retain their separately declared prior.",
        whole_predictor_r2d2 = "Whole-predictor R2D2 splits total latent variance T² into explained R²T² and unexplained (1−R²)T². The simplex allocates the explained variance over the addressed non-intercept population columns. Intercepts and columns with their own prior stay outside this allocation.",
        no_allocated_columns = "No population column enters the allocation, so no R² or simplex is introduced and the random-effect SD keeps the total scale.",
        joint_block_allocation = "The joint shared-block allocation uses the same R² and simplex for its margins and included population/contrast components. Each predictor uses its own margin reference; its total-scale expression is reference/√(1−R²), so coefficient variances contain R²/(1−R²).",
        allocation_variance = "V is the sample variance of the selected prepared design column. For a treatment contrast it is the sample variance of its indicator, with m rows at that level among n rows. Modeled completed covariates remain inside that variance expression.",
        degenerate_simplex = "The one-element simplex is deterministically [1]; it introduces no free simplex coordinate.",
        r2d2m2_budget = "This R2D2M2/ICC budget allocates one simplex over {n_phi} components. A margin SD is its reference scale times √(φR²/(1−R²)); this differs from the whole-predictor residual scale T√(1−R²). Unaddressed margins retain their separately inventoried free-scale priors.",
        # Coverage and the Markdown page.
        coverage_gap = "No scientific description for {callable} at {id}",
        complete_description = "Complete model description.",
        authored_documentation = "Authored declaration documentation",
        incomplete_description = "Incomplete model description: {count} parts have no scientific description ({callables}); they are listed under “Coverage gaps” below.",
        incomplete_description_one = "Incomplete model description: 1 part has no scientific description ({callables}); it is listed under “Coverage gaps” below.",
        effective_priors = "Effective priors:",
        logical_parameter_column = "Logical parameter",
        distribution_column = "Distribution and support",
        prior_listing_column = "Prior listing",
        declared_prior = "Declared prior",
        coordinatewise_family = "coordinatewise {families}",
        prior_definition_reference = "{family}; definition {label} below",
        prior_listing_link = "prior listing",
        prior_definitions = "Prior definitions (complete logical IDs, distributions and support):",
        prior_logical_parameter = "Logical parameter: {id}.",
        component_prior_references = "Component prior references:",
        component_column = "Component",
        effective_priors_column = "Effective priors",
        component_reference_keys = "Component reference keys (complete logical IDs):",
        notation = "Notation:",
        rounded_numbers = "Numbers are rounded to {digits} significant digits; digits before the decimal point are all kept.",
        quantity = "Quantity: {name}.",
        expression_part = "a part of {name}",
        symbol = "Symbol: \${symbol}\$.",
        meaning = "Meaning: {meaning}",
        axis = "Axis: {axis}.",
        supplied_unit = "Supplied unit: {unit}",
        coverage_gaps = "Coverage gaps:",
        prior_prefix = "P",
        component_prefix = "C",
        notation_prefix = "N",
    ),
    de = (
        math_improper = "uneigentlich",
        math_no_density = "(keine zusätzliche Dichte)",
        math_scale = "Skala",
        math_rate = "Rate",
        math_shape_scale = "Form,Skala",
        math_shape_rate = "Form,Rate",
        math_log_sd = "log\\,SD",
        math_mean_dispersion = "Mittelwert,Dispersion",
        math_trials_mean_precision = "Versuche,Mittelwert,Präzision",
        math_on = "auf",
        math_continuous = "(stetig)",
        math_integer = "(ganzzahlig)",
        math_shape = "Form",
        math_matrix = "Matrix",
        math_reshape = "Umformung",
        math_column_major = "spaltenweise",
        math_row_major = "zeilenweise",
        math_order = "Ordnung",
        math_select = "Auswahl",
        math_scalar_vector = "Skalar/Vektor",
        math_null = "null",
        math_penalized = "pen",
        math_used = "verwendet",
        math_raw = "roh",
        math_correlation = "Korr",
        math_column = "Spalte",
        math_icar_edges = "Kanten",
        math_icar_sum_to_zero = "weiche Nullsummenbedingung je Komponente",
        math_total_row = "\\mathbf a_{k}^{\\mathsf T}\\text{ ist Zeile }k\\text{ von }A",
        law_normal_sd = "Normalverteilung; das zweite Argument ist die Residualstandardabweichung.",
        law_standard_normal = "Standardnormalverteilung.",
        law_icar = "Intrinsisches CAR-Feld über die deklarierten Nachbarpaare: die Dichte der paarweisen Differenzen mit je einer weichen Nullsummenbedingung pro Zusammenhangskomponente.",
        law_gmrf_multiresolution = "Unabhängige stationäre OU-Innovationspfade, jeweils mit Kanalkovarianz Ω=LLᵀ und exakten Übergängen über ihre gespeicherten Zeitabstände. Diese normierte latente Verteilung hängt von der zeitlichen Länge und L ab; die räumliche Länge bestimmt die deterministischen Lesegewichte.",
        law_gmrf_vecchia = "Normierte gemeinsame Gauß-Verteilung über die gelesenen Positionen und Zeiten × Kanäle: ein Produkt bedingter Gauß-Verteilungen, jede auf einer beschränkten Menge früherer Lesungen, unter der exakten Matérn-×-OU-Korrelation; die Normierung hängt von beiden Längen und von L ab.",
        law_gmrf = "Normierte gemeinsame Gauß-Verteilung über Gitterknoten × Kanäle × angepasste Zeiten. Räumliche Matérn-Präzision, Kanalkorrelation Ω=LLᵀ und exakte stationäre OU-Übergänge bestimmen die Kovarianz; die Normierung hängt von beiden Längen und von L ab.",
        law_improper_flat = "Nicht penalisierter Koeffizient mit uneigentlicher flacher A-priori-Verteilung (konstante Log-Dichte).",
        law_allocation_only = "Diese Deklaration legt latente Koordinaten mit konstanter Log-Dichte an; das separat deklarierte gemeinsame Modell liefert ihre inhaltliche Dichte.",
        law_exponential_rate = "Exponentialverteilung, parametrisiert durch die Rate; ihr Mittelwert bzw. ihre Skala ist der Kehrwert dieser Rate.",
        law_exponential_scale = "Exponentialverteilung, parametrisiert durch die Skala (ihren Mittelwert), nicht durch die Rate.",
        law_gamma_rate = "Gammaverteilung, parametrisiert durch Form und Rate.",
        law_gamma_scale = "Gammaverteilung, parametrisiert durch Form und Skala.",
        law_lognormal_sd = "Log-Normalverteilung; Lage und Standardabweichung liegen auf der Log-Skala.",
        law_student_t_standard = "Standard-Student-t-Verteilung mit den deklarierten Freiheitsgraden, Lage null und Skala eins.",
        law_student_t_location_scale = "Student-t-Verteilung mit Freiheitsgraden, Lage und Skala in dieser Reihenfolge; die Skala ist nicht ihre Standardabweichung.",
        law_affine = "Affine Lage-Skalen-Verteilung der deklarierten Basisfamilie.",
        law_mvnormal_cholesky = "Multivariate Normalverteilung; das zweite Argument ist der untere Cholesky-Faktor der Kovarianz, dessen Produkt mit seiner Transponierten die Kovarianz ergibt.",
        law_negative_binomial_mean = "Negative Binomialverteilung mit Mittelwert μ und Dispersion φ (erstes und zweites Argument): Ihre Varianz ist μ + μ²/φ.",
        law_beta_binomial_mean_precision = "Beta-binomialverteilte Anzahl mit n Versuchen, mittlerer Erfolgswahrscheinlichkeit p und Präzision φ (erstes, zweites und drittes Argument). Die Beta-Mischverteilung hat die Formparameter pφ und (1−p)φ; der Mittelwert der Anzahl ist np und ihre Varianz np(1−p)(n+φ)/(1+φ).",
        law_exact_total = "Dichte der exakten Gesamtwerte: Die Gesamtwerte der Gruppen sind normalverteilt um den absorbierten Populationsanteil, der unter seiner deklarierten A-priori-Verteilung herausintegriert wird.",
        law_declared = "Verteilung {law} mit den deklarierten Argumenten.",
        shape_vector = "Der Formvektor gibt die Größe jeder deklarierten Array-Achse an; seine Indizierung wählt die Ausdehnung dieser Achse.",
        vector_conversion = "Die Vektorumwandlung erhält die Werte; eine Matrix wird spaltenweise abgeflacht, ein Zeilenvektor wird zu einem Spaltenvektor, und ein Vektor bleibt unverändert.",
        matrix_reshape = "Die Umformung füllt eine Matrix mit der angegebenen Zeilen- und Spaltenzahl spaltenweise mit den Einträgen des Vektors.",
        matrix_conversion = "Die Matrixumwandlung erhält die Einträge. Mit expliziter Zeilen- und Spaltenzahl wird standardmäßig spaltenweise aufgefüllt; ein optionales viertes Argument wählt bei null die zeilenweise und andernfalls die spaltenweise Reihenfolge. Bei einer einzelnen Matrix oder einem zweidimensionalen Array bleibt die Indizierung erhalten; bei einem einzelnen Vektor bleibt seine Zeilen- bzw. Spaltenausrichtung erhalten.",
        matrix_replication = "Die Matrixreplikation füllt jede Zelle mit ihrem skalaren Argument, wenn Zeilen- und Spaltenzahl angegeben sind. Mit nur einer Wiederholungszahl wird ein Spaltenvektor als Spalten und ein Zeilenvektor als Zeilen wiederholt.",
        matrix_power = "Die Matrixpotenz mit Exponent k ist das Matrixprodukt aus k Kopien der quadratischen Matrix; sie potenziert nicht die einzelnen Einträge.",
        matrix_exponential = "Das Matrixexponential einer quadratischen Matrix M ist die Reihe I + M + M²/2! + … mit Matrixpotenzen; es wird nicht auf die einzelnen Einträge angewendet.",
        matrix_product = "Dieses Produkt ist das Matrixprodukt seiner Faktoren; es wird nicht eintragsweise multipliziert.",
        transposition = "Die Transposition vertauscht Zeilen- und Spaltenachsen. Für die reellwertigen Modellgrößen haben Adjungierte und Transponierte dieselben Werte.",
        range_grid = "Der Bereich ist das deklarierte arithmetische Gitter: der Startwert plus aufeinanderfolgende Vielfache seiner Schrittweite. Ohne explizite Schrittweite oder Länge ist die Schrittweite eins; eine angegebene Länge bestimmt die Anzahl der Elemente. Ein Endwert wird nur erreicht, wenn er auf diesem Gitter liegt.",
        constant = "`{owner}` wird beim Erstellen des Modells einmal aus vollständigen Datenspalten berechnet, als `{expression}`.",
        constant_fitted = "`{owner}` wird beim Erstellen des Modells einmal aus vollständigen Datenspalten berechnet, als `{expression}`. Der angepasste Wert ist {value}; ein Replay behält ihn bei.",
        colon_range = "Der Doppelpunkt-Bereich verwendet den deklarierten Start- und Endwert mit Schrittweite eins oder, in der Form mit drei Argumenten, die explizite mittlere Schrittweite; den Endwert enthält er nur, wenn dieser erreicht wird.",
        extremum = "Das deklarierte {op} wählt das Extremum seines Vektorarguments bzw. seiner skalaren Argumente.",
        concatenation = "Die Verkettung reiht ihre Argumente in ihrer Reihenfolge zu einem Vektor aneinander; ein skalares Argument trägt ein Element bei.",
        vector_prior = "Jede Koordinate dieses Vektors folgt unabhängig derselben separat beschriebenen A-priori-Verteilung; die Dichte ist ihr Produkt.",
        family_by = "Die Verteilungsfamilie wird durch ganzzahlige Daten gewählt, das erste Argument: Wo der Code k ist, folgt der Wert der k-ten der danach angegebenen, separat beschriebenen Verteilungen, in der geschriebenen Reihenfolge. Ein Code mit einem Eintrag je Element wählt für jedes Element; eine einzelne ganze Zahl wählt für alle.",
        cell_shares_coordinates = "Die K − 1 Koordinaten einer latenten Zellgröße mit gegebener Summe, ein Block je Zelle: die positiven Werte mit dieser Summe, mit der angegebenen Verteilung der Zelle an diesen Werten und der Variablentransformation.",
        cell_simplex_coordinates = "Die K − 1 Koordinaten einer Dirichlet-verteilten latenten Zellgröße, ein Block je Zelle: der Simplex softmax(sum_to_zero_constrain(y)), mit der angegebenen Dirichlet-Verteilung der Zelle daran und der Variablentransformation.",
        cell_stick_simplex_coordinates = "Die K − 1 Stab-Koordinaten einer Dirichlet-verteilten latenten Zellgröße, deren Konzentration von geschätzten Modellgrößen abhängt, ein Block je Zelle: Stab k erhält den Anteil V_k dessen, was die vorangehenden Stäbe übrig lassen, mit logit(V_k) = log σ(s_k) / a_k − log σ(−s_k) / b_k und b_k als Summe der nachfolgenden Konzentrationen, unter der angegebenen Dirichlet-Verteilung der Zelle samt Variablentransformation.",
        matrix_prior = "Jeder Eintrag dieser Matrix folgt unabhängig derselben separat beschriebenen A-priori-Verteilung; die Dichte ist ihr Produkt.",
        matrix_rows_prior = "Jede Zeile dieser Matrix folgt unabhängig derselben separat beschriebenen A-priori-Verteilung eines Vektors; die Dichte ist ihr Produkt.",
        matrix_cols_prior = "Jede Spalte dieser Matrix folgt unabhängig derselben separat beschriebenen A-priori-Verteilung eines Vektors; die Dichte ist ihr Produkt.",
        matrix_slices = "`eachrow` und `eachcol` lesen eine Matrix als ihre Zeilen bzw. Spalten, ein Vektor je Zeile oder Spalte.",
        hidden_markov = "Die Folge wird durch einen verborgenen Zustand beobachtet, der sich als Markow-Kette über die Zustände bewegt: Der erste Zustand hat die Wahrscheinlichkeiten des ersten Arguments, ein Übergang von Zustand i zu Zustand j hat die Wahrscheinlichkeit in Zeile i, Spalte j des zweiten, und die Beobachtung jedes Schritts folgt der Verteilung ihres Zustands aus dem dritten. Die Dichte summiert über alle Zustandspfade (Vorwärtsalgorithmus).",
        hidden_markov_log_weights = "Die Folge wird durch einen verborgenen Zustand beobachtet, der sich als Markow-Kette über die Zustände bewegt: Das erste Argument enthält die Logarithmen der Gewichte des ersten Zustands, Zeile i, Spalte j des zweiten den Logarithmus des Gewichts eines Übergangs von Zustand i zu Zustand j, und die Beobachtung jedes Schritts folgt der Verteilung ihres Zustands aus dem dritten. Die Dichte summiert über alle Zustandspfade (Vorwärtsalgorithmus).",
        coordinatewise_prior = "Diese A-priori-Verteilung eines Vektors ist ein Produkt unabhängiger A-priori-Verteilungen je Koordinate. Die tatsächliche Familie, die Argumente und die Grenzen jeder Koordinate bilden eine separat beschriebene Komponente; die Dichte gilt auf dem deklarierten Träger.",
        multi_membership = "Mehrfachzugehörigkeitseffekte verwenden einen gemeinsamen angepassten Satz auf Gruppenebene über {groups} hinweg.",
        multi_membership_normalized = "Jede Zeile summiert ihre zugehörigkeitsspezifischen Gruppenabweichungen mit zeilennormierten Gewichten.",
        multi_membership_unscaled = "Jede Zeile summiert ihre zugehörigkeitsspezifischen Gruppenabweichungen mit unskalierten Gewichten.",
        multi_membership_weights = "Deklarierte Gewichtseingaben: {weights}.",
        equal_weights = "gleiche Gewichte",
        multi_membership_absent = "Eine fehlende Gruppenbezeichnung markiert eine abwesende Zugehörigkeit mit dem Gewicht null.",
        multi_membership_present = "M_j zählt die in Zeile j vorhandenen Zugehörigkeiten.",
        affine_density = "Bei positiver Skala s ist das affine Ergebnis Lage + sZ, wobei Z aus der deklarierten Basisverteilung gezogen wird; die Dichte enthält die Jacobi-Determinante 1/s.",
        affine_student_t = "Bei einer Student-t-Basis ist s die Student-t-Skala; die SD ist s√(ν/(ν−2)) für ν>2, und für ν≤2 existiert keine endliche Varianz.",
        truncation = "Die Trunkierung bedingt die deklarierte Basisverteilung auf ihre Grenzen. F ist ihre Verteilungsfunktion; F(L⁻) ist der linksseitige Grenzwert, der inklusive diskrete Grenzen erhält.",
        censoring = "Die Zensierung trägt an einer endlichen berichteten Grenze die Randwahrscheinlichkeit bei und für exakte innere Werte die Dichte bzw. Wahrscheinlichkeitsmasse der Basisverteilung. F ist die Verteilungsfunktion der Basis; ihr linksseitiger Grenzwert behandelt diskrete obere Grenzen.",
        interval_censored_predictor = "Prädiktorwerte an der deklarierten oberen Nachweisgrenze sind innerhalb ihrer Grenzen latent; Werte oberhalb der Grenze bleiben exakt. Die latente Verteilung und die Grenzen stehen im Inventar der effektiven A-priori-Verteilungen.",
        interval_censored_response = "Die beobachtete Antwort ist der untere Intervallendpunkt. Stetige Intervalle tragen F(U)−F(L) bei; ganzzahlige Intervalle schließen beide Endpunkte ein und tragen F(U)−F(L−1) bei. F ist die Verteilungsfunktion der deklarierten Basis.",
        interval_censored_cell = "Vom latenten Wert der Basisfamilie ist nur bekannt, dass er im Intervall (L, U] liegt; der beobachtete Wert trägt die Anweisung und geht nicht in die Likelihood ein. Stetige und ganzzahlige Familien tragen beide F(U)−F(L) bei, wobei F die Verteilungsfunktion der Basis ist.",
        analytic_weights = "Analytische Gewichte verändern die Präzision der Normalverteilung: Die Residual-SD für Zeile j ist σ geteilt durch √wⱼ. Dies schließt die Normierung der Normalverteilung für diese angepasste SD ein.",
        observation_weights = "Jedes deklarierte Beobachtungsgewicht multipliziert seine punktweise Log-Likelihood; Gewichte ersetzen nicht die Verteilung der Antwort.",
        imputation_split = "Die Imputationsaufteilung verwendet skalare Verteilungsparameter unverändert und wählt aus Vektorparametern die Indizes der fehlenden Zeilen.",
        kernel_input_meaning = "Zelleneingabe `{name}` für Kernel `{owner}`.",
        kernel_input = "Zelleneingabe `{name}` ist \${symbol}\$; ihre Bindung ist separat definiert.",
        kernel_mapping = "Die Kernel-Abbildung K für `{owner}` läuft einmal je deklarierter Gruppe; gⱼ wählt die Gruppe der Ausgabezeile j. Ihre Argumente behalten ihre Zeilen- bzw. Ereignisachsen. Die Bindungen der Zelleneingaben folgen mit separaten definierenden Relationen. Ihre wissenschaftlichen Aufrufe und Zellanweisungen werden separat abgedeckt.",
        plate_cell = "Die folgenden Anweisungen der `@plate`-Zelle `{owner}` gelten für jeden Eintrag \${index}\$ von `{anchor}`.",
        plate_cell_axis = "Die folgenden Anweisungen der `@plate`-Zelle `{owner}` gelten für jeden Index \${index}\$ entlang der ersten Achse von `{anchor}`.",
        plate_cell_groups = "Die folgenden Anweisungen der `@plate`-Zelle `{owner}` gelten für jede Gruppe \${index}\$ von `{group}`, deren Zeilen \${rows}\$ sind.",
        plate_cell_groups_ordered = "Die folgenden Anweisungen der `@plate`-Zelle `{owner}` gelten für jede Gruppe \${index}\$ von `{group}`, deren Zeilen \${rows}\$ sind, aufsteigend nach `{order}`.",
        plate_rows = "`{name} = groups({group} => {cells})` ordnet Eintrag \${index}\$ die Zeilen \${rows}\$ zu, deren `{group}` gleich Eintrag \${index}\$ von `{cells}` ist.",
        plate_rows_ordered = "`{name} = groups({group} => {cells}; order = {order})` ordnet Eintrag \${index}\$ die Zeilen \${rows}\$ zu, deren `{group}` gleich Eintrag \${index}\$ von `{cells}` ist, aufsteigend nach `{order}`.",
        plate_positions = "`indexin(a, b)` enthält für jeden Eintrag von `a` dessen Position in `b`.",
        plate_positions_zero = "`indexin(a, b)` enthält für jeden Eintrag von `a` dessen Position in `b`; `something(…, 0)` enthält 0, wo ein Eintrag keine hat.",
        collection_members = "Modell für {keys} in `{collection}`.",
        cell_latent = "`{name}` ist eine latente Größe der Zelle `{owner}`.",
        additive_proportional_error = "Die Beobachtungs-SD kombiniert additiven und proportionalen Fehler als Wurzel ihrer Quadratsumme; der proportionale Term skaliert die deklarierte Lage zeilenweise.",
        thin_plate_spline = "Ein Thin-Plate-Spline verwendet die angepasste Basis und penalisierte Koeffizienten mit einer separat deklarierten Glättungsskala.",
        tensor_smooth = "Der Tensorprodukt-Glätter kombiniert die beiden angepassten Randbasen; seine Penalisierungsblöcke rr, rn und nr haben unabhängige Glättungsskalen.",
        gaussian_process = "Der Gauß-Prozess verwendet die Kovarianz `{covariance}`. Dabei ist τ seine marginale SD, ℓ seine Längenskala, und x bezeichnet seine deklarierten Achsen: {axes}. Ihre effektiven A-priori-Verteilungen sind separat aufgeführt.",
        hilbert_space_process = "Die Hilbertraum-Approximation eines Gauß-Prozesses verwendet die Kovarianz `{covariance}`. Dabei ist τ ihre marginale SD, ℓ ihre Längenskala, und x bezeichnet ihre deklarierten Achsen: {axes}. Ihre effektiven A-priori-Verteilungen sind separat aufgeführt.",
        isotropic_length_scale = "Alle Achsen teilen sich die isotrope Längenskala.",
        anisotropic_length_scale = "Jede Achse hat ihre eigene anisotrope Längenskala.",
        periodic_harmonics = "Iₖ ist die modifizierte Bessel-Funktion. Die konstante Harmonische entfällt; der Achsenabschnitt der Formel liefert diese Richtung.",
        chosen_covariance = "Die Kovarianz ist diejenige aus {kernels}, die der Datenwert {code} durch ihre Position in dieser Liste auswählt; ein kompiliertes Programm dient jedem Wert von {code}.",
        approximation_domain = "Auf der Achse {axis} hat das Approximationsgebiet das Zentrum c = {center} und die halbe Breite L = {half_width}, mit {size} Sinusfunktionen.",
        approximation_domain_center = "Das Zentrum ist auf dieselbe Dezimalstelle gerundet wie die halbe Breite.",
        approximation_basis_size = "Die Basis hat M = {size} Funktionen: eine für jede Kombination der Sinusfunktionen der Achsen.",
        periodic_basis_size = "Die Summe hat M = {size} Harmonische.",
        masked_rows = "Nur die Zeilen, die {column} markiert, tragen diesen Term. In jeder anderen Zeile ist er null, und ein aus den Daten abgeleitetes Gebiet verwendet nur die markierten Zeilen.",
        anchored_process = "Der Term ist f(x) − f(x₀), die Differenz zu seinem Wert am Anker x₀ = {value}; dort ist er also null.",
        gathered_rows = "Die Basis und jede Projektion werden auf den Zeilen der Achsen angepasst. Jede Ausgabezeile liest dann das Feld an der Achsenzeile, deren Position {column} angibt.",
        multiplied_rows = "In jeder Ausgabezeile wird das Feld mit {column} multipliziert.",
        clamped_extrapolation = "Außerhalb des angepassten Datenbereichs hält eine Vorhersage die Kurve auf ihrem Wert am nächstgelegenen Ende dieses Bereichs.",
        space_periodic_process = "Das Feld ist das Produkt zweier Gauß-Prozess-Teile: einer Hilbertraum-Approximation mit der Kovarianz `exp_quad` über die räumlichen Achsen x = ({axes}) und eines periodischen Kerns mit der Periode {period} über {axis}. Dabei ist τ die marginale SD des Feldes, ℓ₁ die gemeinsame Längenskala der räumlichen Achsen und ℓ₂ die Längenskala des periodischen Kerns. Ihre effektiven A-priori-Verteilungen sind separat aufgeführt.",
        space_periodic_harmonics = "Der periodische Teil hat H = {size} Harmonische; Iₕ ist die modifizierte Bessel-Funktion. Die konstante Harmonische entfällt, daher ist das Feld an jedem Ort über eine volle Periode im Mittel null.",
        grouped_basis_weights = "Die Basisgewichte sind für jede angepasste Gruppe getrennt. Gemeinsame A-priori-Verteilungen für Längenskala und SD bleiben gemeinsam, sofern sie nicht explizit über Gruppen-Hyperprädiktoren modelliert werden.",
        level_correlated_basis_weights = "Die Basisgewichte der Gruppen sind über die Stufenkorrelation `{correlation}` zwischen den Gruppen korreliert: Die Gewichte jeder Basisfunktion über die angepassten Gruppen haben diese Korrelation, bei jeder Frequenz dieselbe (intrinsische Koregionalisierung).",
        multigroup_basis_weights = "Die Basisgewichte der Gruppen sind über die Multigroup-Kohärenz der Stufenkorrelation `{correlation}` mit der Gram-Skala `{tau}` zwischen den Gruppen korreliert: Eine Basisfrequenz ω korreliert die angepassten Gruppen mit exp(-(ρω)²/2 · D2), wobei D2 = 2 `{tau}` (1 - `{correlation}`); langsame Komponenten teilen die Gruppen stärker als schnelle, und auf einer Achse ist die Korrelation zweier Gruppen beim Abstand 0 gleich (1 + D2)^(-1/2).",
        multigroup_coordinate_basis_weights = "Die Basisgewichte der Gruppen sind über die Multigroup-Kohärenz über die Koordinaten {coordinates} der Gruppen mit der räumlichen Skala `{lambda}` zwischen den Gruppen korreliert: Eine Basisfrequenz ω korreliert zwei Gruppen im Abstand d mit exp(-d²/(2r²)), mit der räumlichen Reichweite r = `{lambda}`/(ρω); langsame Komponenten teilen die Gruppen über größere Abstände als schnelle.",
        multigroup_coordinate_inducing = "Die Korrelation jeder Frequenz wird durch Stützpunkte (inducing points) auf einem Gitter mit {k} Punkten je Achse im Abstand √(h₀² + (r/1.5)²) angenähert, mit dem Grundabstand h₀ gleich der Ausdehnung der Koordinaten auf dieser Achse geteilt durch {k} - 1, und auf eine Einheitsdiagonale normiert. Das Gitter löst Reichweiten bis hinab zu r₀ auf, dem 1,25-Fachen des größten Grundabstands; solange `{lambda}` mindestens 2√(ln 100) r₀ beträgt, hat eine Frequenz mit kürzerer Reichweite weniger als 1/100 der spektralen Amplitude bei Frequenz null.",
        multigroup_coordinate_hsgp = "Die Korrelation jeder Frequenz wird durch eine Hilbertraum-Basis aus {k} Sinusfunktionen je Achse über einem Kasten der halben Breite √(L₀² + (3.2r)²) angenähert, mit L₀ gleich {c} mal der halben Ausdehnung der Koordinaten auf dieser Achse, und auf eine Einheitsdiagonale normiert. Die Basis löst Reichweiten bis hinab zu r₀ auf, ihrer Untergrenze der Längenskala auf dem Kasten der halben Breite L₀; solange `{lambda}` mindestens 2√(ln 100) r₀ beträgt, hat eine Frequenz mit kürzerer Reichweite weniger als 1/100 der spektralen Amplitude bei Frequenz null.",
        multigroup_coordinate_positions = "Die Korrelation jeder Frequenz wird durch den Prädiktivprozess von Stützpunkten (inducing points) an den Positionen {positions} angenähert und auf eine Einheitsdiagonale normiert. Ihre Auflösung r₀ wird mit 1,25 Abständen eines Gitters aus ebenso vielen Punkten über die Ausdehnung der Koordinaten angesetzt; solange `{lambda}` mindestens 2√(ln 100) r₀ beträgt, hat eine Frequenz mit kürzerer Reichweite weniger als 1/100 der spektralen Amplitude bei Frequenz null.",
        multigroup_coordinate_own_lambda = "Die räumliche Skala λ ist ein eigener Parameter des Terms mit einer Lognormal-Prior um die größte Ausdehnung der Koordinaten (Standardabweichung 1 auf der Log-Skala), nach unten begrenzt bei 2√(ln 100) r₀, sodass jede Frequenz, die die Näherung nicht auflöst, weniger als 1/100 der Amplitude bei Frequenz null behält.",
        orthogonal_projection = "Die deklarierte lineare Projektion entfernt die Richtungen des Achsenabschnitts und der linearen Achsen. Bei einer konstanten Achse wird nur die Richtung des Achsenabschnitts entfernt.",
        intercept_projection = "Die deklarierte Projektion entfernt die Richtung des Achsenabschnitts: Jede Basisspalte wird über die angepassten Zeilen zentriert, sodass der Term über diese Zeilen zu null summiert.",
        group_projection = "Die Basis wird auf das orthogonale Komplement des gemeinsamen Raums der deklarierten Gruppenindikatoren projiziert. Das Feld summiert sich innerhalb jeder angepassten Stufe jedes Faktors zu null, auch bei einer unbalancierten Tabelle. Vorhersagen verwenden die angepassten Projektionskoeffizienten weiter.",
        orthogonal_projection_by_group = "Die deklarierte lineare Projektion entfernt die Richtungen des Achsenabschnitts und der linearen Achse innerhalb jeder Gruppe, angepasst an die Zeilen dieser Gruppe. Ist die Achse einer Gruppe konstant, wird nur die Richtung ihres Achsenabschnitts entfernt.",
        intercept_projection_by_group = "Die deklarierte Projektion entfernt die Richtung des Achsenabschnitts innerhalb jeder Gruppe: Jede Basisspalte wird über die angepassten Zeilen jeder Gruppe zentriert, sodass der Term jeder Gruppe über ihre Zeilen zu null summiert.",
        partial_centering = "Eine deklarierte partielle Zentrierung ändert die gesampelten Koordinaten und erhält dabei diese spektralen Gewichte auf Modellskala; die tatsächlichen A-priori-Verteilungen der Koordinaten stehen im effektiven Inventar.",
        measurement_error = "Der Messfehler wird mit einer latenten Kovariate und der deklarierten Messstandardabweichung modelliert; die latente A-priori-Verteilung ist separat aufgeführt.",
        fresh_completion = "Die gewählte Vervollständigungsdeklaration liefert für jede Vorhersagezeile neue bedingte Ziehungen.",
        missing_entries = "Fehlende Einträge werden aus dem deklarierten gemeinsamen Modell inferiert; beobachtete Einträge bleiben Daten, auf die bedingt wird. Eine deterministische Ersetzung ist nicht impliziert.",
        flat_shares = "Die Anteilskoordinaten der gruppierten fehlenden Einträge tragen keine eigene Dichte: Die beobachteten Gruppenreste tragen die deklarierte Verteilung an diesen Einträgen, bedingt auf die Summe jeder Gruppe.",
        missing_entries_totals = "Fehlende Einträge werden aus dem deklarierten Modell inferiert; beobachtete Einträge bleiben Daten, auf die bedingt wird. Innerhalb jeder aufgeführten Gruppe summieren sich die Einträge zur bekannten Summe der Gruppe: Die fehlenden sind diese Summe abzüglich der beobachteten, in Anteile aufgeteilt, und ihre Verteilung ist die deklarierte, bedingt auf diese Summe.",
        covariance_factor = "Der Kovarianzfaktor kombiniert positive marginale SDs mit einem LKJ-Cholesky-Faktor der Korrelation. Ihre tatsächlichen A-priori-Verteilungen für Skalen und Korrelation stehen im effektiven Inventar; die Kovarianz ist der Faktor mal seiner Transponierten.",
        covariance_scales_meaning = "Positiver Vektor der marginalen SDs für den Kovarianzfaktor `{owner}`.",
        covariance_correlation_meaning = "Unterer Cholesky-Faktor der Korrelation für `{owner}`.",
        joint_column = "Die Spalte wählt ihre deklarierte Koordinate aus jeder zeilenweise angeordneten gemeinsamen Antwort: Koordinate (Zeile−1) × Blockbreite + Spalte.",
        joint_column_draw = "Jede gewählte Koordinate ist eine neue bedingte Vorhersageziehung.",
        joint_column_missing = "Beobachtete Koordinaten bleiben fest, und fehlende Koordinaten sind die latenten Werte des gemeinsamen Modells.",
        monotonic = "Der geordnete Prädiktor verwendet kumulative Simplex-Anteile über die angepasste Stufenreihenfolge. `mo` hat einen gesampelten Populationskoeffizienten; `mo1` addiert den Kontrast mit Einheitsamplitude direkt. Die A-priori-Verteilungen der Simplizes sind separat aufgeführt.",
        autoregressive = "Der AR(1)-Zustand wird über einen gesampelten Populationskoeffizienten addiert. Seine Persistenz ist der tanh eines standardnormalverteilten Parameters; die Innovationen sind standardnormalverteilt.",
        damped_walk = "Die gruppierte gedämpfte Irrfahrt verwendet den deklarierten angepassten Korrelationsfaktor L. Ihr Anfangszustand hat die stationäre Kovarianz σ²LLᵀ, und ihre nachfolgenden Innovationen erhalten diese Kovarianz.",
        damped_walk_independent = "Die gruppierte gedämpfte Irrfahrt hat unabhängige Stufen. Der Anfangszustand jeder Stufe hat die stationäre Varianz σ², und ihre nachfolgenden Innovationen erhalten diese Varianz.",
        random_walk = "Eine Irrfahrt addiert Innovationen entlang der deklarierten geordneten Zeitachse.",
        random_walk_second_order = "Eine Irrfahrt zweiter Ordnung beginnt bei null mit einer Innovation als erstem Zuwachs; jede weitere Innovation ist eine zweite Differenz entlang der deklarierten geordneten Zeitachse.",
        random_walk_sum_to_zero = "Eine intrinsische Irrfahrt entlang der deklarierten geordneten Zeitachse: Ihre Differenzen der angegebenen Ordnung sind Innovationen, und eine weiche Summe-null-Bedingung über ihre Werte legt ihr Niveau fest, sodass der Achsenabschnitt der Formel das mittlere Niveau ist. Der lineare Trend einer Irrfahrt zweiter Ordnung hat einen flachen Prior.",
        space_time_gmrf_multiresolution = "Das Raum-Zeit-Feld liest eine dünn besetzte, normierte räumliche Basis gemeinsamer stationärer OU-Pfade. Die Basis approximiert ein isotropes Matérn-Feld mit Glattheit ν=1 über räumliche Nächste-Nachbarn-Bedingungen und beschränkte inverse Mehrskalenfaktoren. Die exponentielle zeitliche Kovarianz ist an allen angepassten Lesezeiten exakt, auch bei unregelmäßiger Abdeckung und Lücken; Ω ist die deklarierte Kanalkorrelation (standardmäßig die Einheitsmatrix). Normierte Zeilen liefern die exakte marginale SD σ. Jede Innovation speichert nur die Zeiten ihrer Leser. Die praktische räumliche Reichweite ist ρ=2ℓ_s. Die räumliche Genauigkeit muss auf der Leseabdeckung geprüft werden; ein höherer Rang garantiert keine monotone punktweise Verbesserung. Priors der Hyperparameter sind separat aufgeführt.",
        space_time_gmrf_vecchia = "Das Raum-Zeit-Feld hat pro Kanal einen Zustand an jeder gelesenen Position und Zeit, ohne Gitter. Seine Verteilung ist eine dünn besetzte Nächste-Nachbarn-Präzision (Vecchia) als Approximation eines isotropen Matérn-Feldes mit Glattheit ν=1, mit stationärer OU-Korrelation in der Zeit; Ω ist die deklarierte Kanalkorrelation (standardmäßig die Einheitsmatrix). Jede Lesung bedingt auf eine aus den Daten gewählte beschränkte Menge N(i) früherer Lesungen: nahe Positionen zur selben Zeit, die vorige Lesung dieser Positionen und der eigenen, sonst die nächstgelegenen jüngsten früheren Lesungen. Innerhalb jeder bedingenden Menge sind die Korrelationen exakt; die gemeinsame Kovarianz approximiert die exakte über N(i), einschließlich ihres zeitlichen Faktors bei unregelmäßiger Leseabdeckung. Die praktische räumliche Reichweite ist ρ=2ℓ_s. Priors der Hyperparameter sind separat aufgeführt.",
        space_time_gmrf = "Das Raum-Zeit-Feld verwendet ein dreieckiges Finite-Elemente-Gitter mit diagonalisierter Massenmatrix C, Steifigkeitsmatrix G und natürlichen Neumann-Randbedingungen als Approximation eines isotropen Matérn-Feldes mit Glattheit ν=1. Die Zeit folgt stationären OU-Übergängen über die tatsächlichen Zeitabstände; Ω ist die deklarierte Kanalkorrelation (standardmäßig die Einheitsmatrix). Jede Zeile liest drei baryzentrisch gewichtete Knotenwerte zur angepassten Zeit und zum Kanal. Die SD σ ist die nominelle marginale SD des Kontinuums; Gitterauflösung und Ränder beeinflussen die Varianz auf dem endlichen Gitter. Die praktische räumliche Reichweite ist ρ=2ℓ_s. Die A-priori-Verteilungen der Hyperparameter stehen separat.",
        spatial_gmrf = "Das räumliche Feld hat keine Zeitachse. Es verwendet ein dreieckiges Finite-Elemente-Gitter mit diagonalisierter Massenmatrix C, Steifigkeitsmatrix G und natürlichen Neumann-Randbedingungen als Approximation eines isotropen Matérn-Feldes mit Glattheit ν=1. Jede Zeile liest drei baryzentrisch gewichtete Knotenwerte. Die SD σ ist die nominelle marginale SD des Kontinuums; Gitterauflösung und Ränder beeinflussen die Varianz auf dem endlichen Gitter. Die praktische räumliche Reichweite ist ρ=2ℓ_s. Die A-priori-Verteilungen der Hyperparameter stehen separat.",
        spatial_gmrf_vecchia = "Das räumliche Feld hat keine Zeitachse und einen Zustand an jeder gelesenen Position, ohne Gitter. Seine Verteilung ist eine dünn besetzte Nächste-Nachbarn-Präzision (Vecchia) als Approximation eines isotropen Matérn-Feldes mit Glattheit ν=1. Jede Lesung bedingt auf eine aus den Daten gewählte beschränkte Menge N(i) naher früherer Positionen. Innerhalb jeder bedingenden Menge sind die Korrelationen exakt; die gemeinsame Kovarianz approximiert die exakte über N(i). Die praktische räumliche Reichweite ist ρ=2ℓ_s. Priors der Hyperparameter sind separat aufgeführt.",
        spatial_gmrf_multiresolution = "Das räumliche Feld hat keine Zeitachse. Es liest eine dünn besetzte, normierte räumliche Basis unabhängiger standardnormalverteilter Innovationen. Die Basis approximiert ein isotropes Matérn-Feld mit Glattheit ν=1 über räumliche Nächste-Nachbarn-Bedingungen und beschränkte inverse Mehrskalenfaktoren. Normierte Zeilen liefern die exakte marginale SD σ. Die praktische räumliche Reichweite ist ρ=2ℓ_s. Die räumliche Genauigkeit muss auf der Leseabdeckung geprüft werden; ein höherer Rang garantiert keine monotone punktweise Verbesserung. Priors der Hyperparameter sind separat aufgeführt.",
        areal_effect = "Der areale Effekt wird über das Gebiet jeder Zeile indiziert. Sein intrinsisches CAR-Feld φ hat die Dichte der paarweisen Differenzen über die deklarierten Nachbarpaare (i ~ j) und je eine weiche Nullsummenbedingung pro Zusammenhangskomponente der Gebiete mit Nachbarn.",
        areal_bym2 = "BYM2 mischt φ mit unabhängigem standardnormalverteiltem Gebietsrauschen θ; ρ ist der räumlich strukturierte Anteil der Varianz und s_c der angepasste Skalierungsfaktor der Komponente c, sodass σ eine marginale SD ist. Ein Gebiet ohne Nachbarn behält nur σθ.",
        areal_icar_isolated = "Ein Gebiet ohne Nachbarn hat keinen räumlichen Effekt.",
        areal_icar_scaled = "φ wird in jedem Gebiet durch √s_c geteilt, mit s_c dem angepassten Skalierungsfaktor seiner Zusammenhangskomponente, sodass σ eine marginale SD ist; ein Gebiet ohne Nachbarn hat einen eigenen standardnormalverteilten Effekt σθ.",
        differenced_autoregressive = "Die ersten Differenzen folgen einem AR(1)-Prozess; der Achsenabschnitt der Formel liefert das Anfangsniveau, und die integrierte Trajektorie hat keinen zusätzlichen Populationskoeffizienten.",
        submodel_output = "`{owner}` ist der Rückgabewert des eingebundenen wissenschaftlichen Teilmodells; dessen interne Parameter und Aufrufe werden separat beschrieben.",
        assignment = "`{owner}` ist eine deterministische Zuweisung der deklarierten Argumente.",
        predictor = "`{owner}` kombiniert die deklarierten Populations-, Gruppen- und strukturierten Terme.",
        population_intercept = "Ein Populations-Achsenabschnitt ist enthalten.",
        no_population_intercept = "Ein Populations-Achsenabschnitt ist nicht enthalten.",
        factor_levels = "Die Summe für `{name}` läuft über alle Stufen {levels}.",
        factor_levels_reference = "Die Summe für `{name}` läuft über die Stufen {levels}. Die Referenzstufe ist {reference}.",
        prepared_column_meaning = "Vorbereitete `{kind}`-Designspalte `{column}` für den Prädiktor `{owner}`; ihre angepassten Konstanten sind separat definiert.",
        centering_constant_meaning = "Angepasste Zentrierungskonstante für `{column}` in `{owner}`.",
        scaling_constant_meaning = "Angepasste Skalierungskonstante für `{column}` in `{owner}`.",
        observation_conditioned = "`{owner}` trägt eine Beobachtungs-Likelihood bei.",
        observation_held_out = "`{owner}` wird zurückgehalten: Die zugehörige Dichte trägt nicht zu dieser Anpassung bei.",
        observation_latent_parameter = "`{owner}` ist ein unbeobachteter gesampelter Parameter. Die deklarierte bedingte Dichte trägt zum gemeinsamen Modell bei und ist im Inventar der effektiven A-priori-Verteilungen enthalten.",
        observation_covariate_draw = "`{owner}` wird für jede Vorhersagezeile neu aus der deklarierten bedingten Verteilung gezogen, mit den beibehaltenen Modellparametern.",
        observation_partially_observed = "`{owner}` ist teilweise beobachtet: {observed} Einträge bleiben feste Daten, und {missing} fehlende Einträge sind latente Koordinaten. Die deklarierte Familie liefert ihre gemeinsame Dichte; der gesamte vervollständigte Vektor ist keine unbedingte Ziehung.",
        observation_unconditioned = "`{owner}` ist nicht durch Daten bedingt und wird aus dem deklarierten Modell generiert.",
        intermediate_expression_meaning = "Zwischenausdruck; seine exakte definierende Relation ist separat aufgeführt.",
        group_deviations = "Die Gruppenabweichungen für `{group}` haben {n_terms} Koeffizient(en) über {n_groups} angepasste Stufen hinweg.",
        shared_covariance_block = "Die deklarierte ID nutzt einen gemeinsamen Kovarianzblock für ihre Prädiktoren.",
        independent_covariance_block = "Dieser Block ist unabhängig von separat deklarierten Blöcken.",
        correlated_margins = "Seine Koeffizienten sind korreliert.",
        uncorrelated_margins = "Er hat keine geschätzte Korrelation.",
        known_correlation = "Seine Korrelation wird nicht geschätzt: Sie ist auf eine bekannte Matrix festgelegt.",
        identity_correlation = "Seine Korrelation ist auf die Einheitsmatrix festgelegt: Seine Koeffizienten sind unabhängig.",
        stratified_covariance = "Die Kovarianzfaktoren sind für jedes deklarierte Stratum getrennt; s(i) ist die angepasste Zuordnung der Gruppen zu den Strata.",
        level_correlated_groups = "Seine Stufen sind über die Stufenkorrelation `{correlation}` miteinander korreliert: Die Abweichungen jedes Koeffizienten über die angepassten Stufen haben diese Korrelation, während jede Stufe die Kovarianz des Blocks behält.",
        exact_total_deviations = "Diese Abweichungen werden nicht direkt gesampelt: Die Anpassung sampelt die exakten Gesamtwerte der Gruppen von `{owner}`, die separat beschrieben sind, und gewinnt die Abweichungen in den generierten Größen zurück.",
        student_t_deviations = "Seine Abweichungen sind multivariat Student-t-verteilt mit {nu} Freiheitsgraden: Der normalverteilte Abweichungsvektor jeder Stufe wird mit der Wurzel eines invers-gammaverteilten Mischungsgewichts skaliert, das alle Koeffizienten dieser Stufe teilen; daher ist die Skalenmatrix die Kovarianz der Normalverteilung, und ausreißende Stufen sind in allen Koeffizienten zugleich Ausreißer.",
        covariance_block_meaning = "Kovarianzblock {index}; geordnete Koeffizienten: {margins}.",
        exact_total_effect = "`{owner}` sampelt die Gesamtwerte der Gruppen von `{group}` direkt als exakte Gesamtkoeffizienten. Der Gesamtwert der Spalte k für Gruppe i ist der Populationsanteil (Aβ)ₖ plus die Abweichung des Zufallseffektblocks dieser Spalte. Die absorbierten Populationskoeffizienten β ({columns}) behalten ihre deklarierten A-priori-Verteilungen aus dem effektiven Inventar und werden exakt herausintegriert: Die Gesamtwerte tragen die marginale Dichte, und die Posteriori-Verteilung der Gesamtwerte und SDs ist die der konventionellen Parametrisierung. β wird in den generierten Größen aus seiner exakten bedingten Normalverteilung zurückgewonnen; m und q sind die A-priori-Lagen und -Präzisionen von β.",
        student_t_scale_mixture = "Student-t-A-priori-Verteilungen der Population verwenden ihre exakte Darstellung als Skalenmischung von Normalverteilungen: Koeffizient a hat die Präzision qₐλₐ mit λₐ ~ Gamma(νₐ/2, νₐ/2), separat inventarisiert; Koeffizienten ohne Mischung haben λₐ = 1.",
        zero_precision = "Ein Koeffizient mit A-priori-Präzision null hat eine uneigentliche flache A-priori-Verteilung und wird gegen eine konstante Dichte integriert.",
        group_level_predictor = "{columns} ist ein Prädiktor auf Gruppenebene: konstant innerhalb jeder Stufe von `{group}` oder eine Spalte einer zufälligen Steigung mal einem Wert je Stufe. Der Populationsanteil von Gruppe i ist (A(wᵢ∘β))ₖ, wobei wᵢ für einen Koeffizienten, der einer zufälligen Spalte zugeordnet ist, 1 enthält und für jede Spalte auf Gruppenebene den Wert der Stufe i; W stapelt die wᵢ.",
        group_level_predictors = "{columns} sind Prädiktoren auf Gruppenebene: konstant innerhalb jeder Stufe von `{group}` oder eine Spalte einer zufälligen Steigung mal einem Wert je Stufe. Der Populationsanteil von Gruppe i ist (A(wᵢ∘β))ₖ, wobei wᵢ für einen Koeffizienten, der einer zufälligen Spalte zugeordnet ist, 1 enthält und für jede Spalte auf Gruppenebene den Wert der Stufe i; W stapelt die wᵢ.",
        r2_meaning = "Erklärter Anteil an der Gesamtvarianz des gesamten Prädiktors.",
        simplex_shares_meaning = "Simplex-Anteile der erklärten Varianz des gesamten Prädiktors.",
        total_scale_meaning = "Latente Gesamtskala des gesamten Prädiktors.",
        budget_r2_meaning = "R² für dieses Allokationsbudget des geteilten Blocks, gemessen an den Referenzskalen seiner Koeffizienten.",
        budget_simplex_meaning = "Ein Simplex über die Koeffizienten und alle eingeschlossenen Populations- bzw. Kontrastterme dieses Budgets.",
        derived_block_scales = "Die marginalen SDs dieses Kovarianzblocks werden aus der deklarierten R2D2-Allokation in der Koeffizientenreihenfolge {margins} abgeleitet; sie erhalten keine unabhängige A-priori-Verteilung für eine gesampelte Skala. Die Korrelationen behalten ihre separat deklarierte A-priori-Verteilung.",
        whole_predictor_r2d2 = "R2D2 für den gesamten Prädiktor teilt die latente Gesamtvarianz T² in den erklärten Anteil R²T² und den unerklärten Anteil (1−R²)T². Der Simplex verteilt die erklärte Varianz auf die adressierten Populationsspalten ohne Achsenabschnitt. Achsenabschnitte und Spalten mit eigener A-priori-Verteilung bleiben außerhalb dieser Allokation.",
        no_allocated_columns = "Keine Populationsspalte geht in die Allokation ein; daher werden weder R² noch ein Simplex eingeführt, und die SD des Zufallseffekts behält die Gesamtskala.",
        joint_block_allocation = "Die gemeinsame Allokation des geteilten Blocks verwendet dasselbe R² und denselben Simplex für ihre Koeffizienten und die eingeschlossenen Populations- bzw. Kontrastterme. Jeder Prädiktor verwendet seine eigene Koeffizientenreferenz; sein Ausdruck für die Gesamtskala ist Referenz/√(1−R²), sodass die Koeffizientenvarianzen R²/(1−R²) enthalten.",
        allocation_variance = "V ist die Stichprobenvarianz der gewählten vorbereiteten Designspalte. Für einen Treatment-Kontrast ist es die Stichprobenvarianz seines Indikators, mit m Zeilen auf dieser Stufe unter n Zeilen. Modellierte vervollständigte Kovariaten bleiben innerhalb dieses Varianzausdrucks.",
        degenerate_simplex = "Der einelementige Simplex ist deterministisch [1]; er führt keine freie Simplex-Koordinate ein.",
        r2d2m2_budget = "Dieses R2D2M2/ICC-Budget verteilt einen Simplex über {n_phi} Anteile. Die SD eines Koeffizienten ist seine Referenzskala mal √(φR²/(1−R²)); dies unterscheidet sich von der Residualskala T√(1−R²) des gesamten Prädiktors. Nicht adressierte Koeffizienten behalten ihre separat inventarisierten A-priori-Verteilungen mit freier Skala.",
        coverage_gap = "Keine wissenschaftliche Beschreibung für {callable} bei {id}",
        complete_description = "Vollständige Modellbeschreibung.",
        authored_documentation = "Dokumentation der Deklarationen aus dem Quelltext",
        incomplete_description = "Unvollständige Modellbeschreibung: {count} Teile haben keine wissenschaftliche Beschreibung ({callables}); sie sind unten unter „Abdeckungslücken“ aufgeführt.",
        incomplete_description_one = "Unvollständige Modellbeschreibung: 1 Teil hat keine wissenschaftliche Beschreibung ({callables}); er ist unten unter „Abdeckungslücken“ aufgeführt.",
        effective_priors = "Effektive A-priori-Verteilungen:",
        logical_parameter_column = "Logischer Parameter",
        distribution_column = "Verteilung und Träger",
        prior_listing_column = "A-priori-Verzeichnis",
        declared_prior = "Deklarierte A-priori-Verteilung",
        coordinatewise_family = "koordinatenweise {families}",
        prior_definition_reference = "{family}; Definition {label} unten",
        prior_listing_link = "Verzeichniseintrag",
        prior_definitions = "Definitionen der A-priori-Verteilungen (vollständige logische IDs, Verteilungen und Träger):",
        prior_logical_parameter = "Logischer Parameter: {id}.",
        component_prior_references = "A-priori-Verweise der Komponenten:",
        component_column = "Komponente",
        effective_priors_column = "Effektive A-priori-Verteilungen",
        component_reference_keys = "Schlüssel der Komponentenverweise (vollständige logische IDs):",
        notation = "Notation:",
        rounded_numbers = "Zahlen sind auf {digits} signifikante Stellen gerundet; alle Stellen vor dem Dezimaltrennzeichen bleiben erhalten.",
        quantity = "Größe: {name}.",
        expression_part = "ein Teil von {name}",
        symbol = "Symbol: \${symbol}\$.",
        meaning = "Bedeutung: {meaning}",
        axis = "Achse: {axis}.",
        supplied_unit = "Angegebene Einheit: {unit}",
        coverage_gaps = "Abdeckungslücken:",
        prior_prefix = "P",
        component_prefix = "K",
        notation_prefix = "N",
    ),
)

# `{name}` directly after a letter, `\`, `_` or `^` is a LaTeX group, not a placeholder.
const _BRMD_PLACEHOLDER = r"(?<![A-Za-z\\_^])\{([A-Za-z_]+)\}"
_brmd_placeholders(text) = Set(Symbol(m[1]) for m in eachmatch(_BRMD_PLACEHOLDER, text))

"""
    description_texts(locale::Symbol=:en; texts...) -> BRMDescriptionTexts

The [`BRMDescriptionTexts`](@ref) for `locale` (`:en` or `:de`), with any of its
texts replaced by keyword:

```julia
const DE = description_texts(:de; effective_priors="A-priori-Verteilungen:")
description = brm_description(d; labels, texts=DE)
brm_description_markdown(description)   # German throughout
```

An unknown locale or text name throws an `ArgumentError`, and so does a text
that drops a placeholder the English text has or adds one it lacks.
"""
function description_texts(locale::Symbol=:en; texts...)
    haskey(_BRMD_TEXT_LOCALES, locale) || throw(ArgumentError(string("description_texts: unknown locale ",
        repr(locale), "; available: ", join(repr.(keys(_BRMD_TEXT_LOCALES)), ", "))))
    english = _BRMD_TEXT_LOCALES.en
    names = keys(english)
    for name in keys(texts)
        name in names || throw(ArgumentError(string("description_texts: unknown text ", repr(name),
            "; texts are ", join(names, ", "))))
    end
    merged = merge(getfield(_BRMD_TEXT_LOCALES, locale), (; (k => string(v) for (k, v) in pairs(texts))...))
    for name in names
        haskey(merged, name) || throw(ArgumentError(string("description_texts: locale ", repr(locale),
            " has no text ", repr(name))))
        expected = _brmd_placeholders(english[name])
        found = _brmd_placeholders(merged[name])
        found == expected || throw(ArgumentError(string("description_texts: ", name, " takes ",
            isempty(expected) ? "no placeholders" : join(("{$p}" for p in sort!(collect(expected))), ", "),
            "; got ", isempty(found) ? "none" : join(("{$p}" for p in sort!(collect(found))), ", "))))
    end
    BRMDescriptionTexts(locale, NamedTuple{names}(Tuple(merged[name] for name in names)))
end

const _BRMD_EN_TEXTS = description_texts(:en)

function Base.show(io::IO, t::BRMDescriptionTexts)
    base = getfield(_BRMD_TEXT_LOCALES, t.locale)
    changed = count(name -> t.texts[name] != base[name], keys(t.texts))
    print(io, "description_texts(", repr(t.locale), iszero(changed) ? "" : "; $changed replaced texts", ")")
end

# A text with its placeholders filled in. Inserted values are not rescanned.
_brmd_text(t::BRMDescriptionTexts, name::Symbol; values...) =
    replace(getfield(t.texts, name), _BRMD_PLACEHOLDER => m -> _brmd_value_text(t, values[Symbol(m[2:end-1])]))
# A value in a sentence. A collection that holds no number to round prints as
# Julia prints it; in any other, each number prints as it does on its own.
_brmd_value_text(t, x) = _brmd_rounds(t.digits, x) ? _brmd_element_text(t.digits, x) : string(x)
_brmd_element_text(_digits, x) = repr(x)
_brmd_element_text(digits, x::AbstractFloat) = _brmd_number(digits, x)
_brmd_element_text(digits, xs::AbstractArray) = string(map(x -> _brmd_rounded(digits, x), xs))
_brmd_element_text(digits, xs::AbstractVector) =
    string("[", join((_brmd_element_text(digits, x) for x in xs), ", "), "]")
_brmd_element_text(digits, xs::Tuple) =
    string("(", join((_brmd_element_text(digits, x) for x in xs), ", "), length(xs) == 1 ? ",)" : ")")
_brmd_element_text(digits, xs::NamedTuple) =
    string("(", join((string(k, " = ", _brmd_element_text(digits, x)) for (k, x) in pairs(xs)), ", "),
        length(xs) == 1 ? ",)" : ")")

# Finished text with every name BRM generated for a group of a record collection
# as print shows it (`_brm_shown_names`), in LaTeX (`endpoints\\_1\\_base`) as in
# prose. Whole identifiers only, and never the target of a link.
const _BRMD_IDENTIFIER = r"\]\([^)]*\)|\b(?:id|href)=\"[^\"]*\"|(?<![\p{L}\p{N}_\\])[\p{L}_](?:[\p{L}\p{N}_]|\\_)*"
_brmd_shown_text(t::BRMDescriptionTexts, text::AbstractString) = isnothing(t.names) ? text :
    replace(text, _BRMD_IDENTIFIER => function (token)
        name = Symbol(replace(token, "\\_" => "_"))
        shown = _brm_shown_name(t.names, name)
        shown === name ? token : occursin("\\_", token) ? replace(string(shown), "_" => "\\_") : string(shown)
    end)
_brmd_shown_text(t, texts::Tuple) = map(text -> _brmd_shown_text(t, text), texts)

# A number to `digits` significant digits that keeps every digit before the
# decimal point. A number this leaves alone prints as Julia prints it; one
# without decimals left prints without a point (`1493.37` as `1493`).
_brmd_whole_digits(x::AbstractFloat) = ndigits(trunc(Int, x))
_brmd_rounded(_digits, x) = x
_brmd_rounded(digits::Int, x::AbstractFloat) = !isfinite(x) || isinteger(x) ? x :
    round(x; sigdigits=max(digits, _brmd_whole_digits(x)))
_brmd_number(_digits, x) = string(x)
function _brmd_number(digits::Int, x::AbstractFloat)
    rounded = _brmd_rounded(digits, x)
    isequal(rounded, x) || _brmd_whole_digits(x) < digits ? string(rounded) : string(Int(rounded))
end
# Whether `digits` changes a number `x` holds, so that the page has to say so.
_brmd_rounds(_digits, _x) = false
_brmd_rounds(digits, x::AbstractFloat) = !isequal(_brmd_rounded(digits, x), x)
_brmd_rounds(digits, xs::Union{Tuple,NamedTuple,AbstractArray}) = any(x -> _brmd_rounds(digits, x), values(xs))
