# Statistical model bodies adopted from RKPPL library.jl at
# e005f231c1feb93e4eb1c636f238ccb02fc1cb9e; input SHA256:
# fa87d6cb5ede8b258a413ed61dbb5afd298cf6bf51e105159353ff466c0c8f0c.
# PK-specific bodies belong to a downstream package.
# The RK extension constructs submodel values from these syntax trees on
# first use. Shared preparation serves BRM's backends.
const _BRM_STATISTICAL_MODELS = (
    ordered_logistic = :(
ordered_logistic(eta, K) = begin
    cutpoints ~ Ordered(Normal(0, 1), K - 1)
    y .~ OrderedLogistic.(eta, Ref(cutpoints))
    return y
end
    ),
    penalized_smooth = :(
penalized_smooth(X, Z) = begin
    b[axes(X, 2)] .~ Flat.()
    sd ~ HalfNormal(1)
    z[axes(Z, 2)] .~ Normal.(0, 1)
    return X * b .+ Z * (sd .* z)
end
    ),
    t2_smooth = :(
t2_smooth(X, Zrr, Zrn, Znr) = begin
    b[axes(X, 2)] .~ Flat.()
    sd[1:3] .~ HalfNormal.(1)
    z_rr[axes(Zrr, 2)] .~ Normal.(0, 1)
    z_rn[axes(Zrn, 2)] .~ Normal.(0, 1)
    z_nr[axes(Znr, 2)] .~ Normal.(0, 1)
    return X * b .+ Zrr * (sd[1] .* z_rr) .+ Zrn * (sd[2] .* z_rn) .+
        Znr * (sd[3] .* z_nr)
end
    ),
    hsgp_effect = :(
hsgp_effect(PHI, lambda) = begin
    rho_floor = maximum(hsgp_rho_floors(lambda))
    rho ~ truncated(LogNormal(0, 1), rho_floor, Inf)
    sigma ~ LogNormal(0, 1)
    z[axes(PHI, 2)] .~ Normal.(0, 1)
    return PHI * (hsgp_sqrt_spd(lambda, sigma, rho) .* z)
end
    ),
    hsgp_periodic_effect = :(
hsgp_periodic_effect(PHI, harmonics) = begin
    rho_floor = hsgp_periodic_rho_floor(harmonics)
    rho ~ truncated(LogNormal(0, 1), rho_floor, Inf)
    sigma ~ LogNormal(0, 1)
    z[axes(PHI, 2)] .~ Normal.(0, 1)
    return PHI * (hsgp_periodic_sqrt_spd(harmonics, sigma, rho) .* z)
end
    ),
    hsgp_grouped_effect = :(
hsgp_grouped_effect(PHI, lambda, g) = begin
    rho_floor = maximum(hsgp_rho_floors(lambda))
    rho_mu ~ Normal(0, 1)
    rho_sd ~ HalfNormal(1)
    rho_z[levels(g)] .~ Normal.(0, 1)
    rho = max.(exp.(rho_mu .+ rho_sd .* rho_z), rho_floor)
    sigma_mu ~ Normal(0, 1)
    sigma_sd ~ HalfNormal(1)
    sigma_z[levels(g)] .~ Normal.(0, 1)
    sigma = exp.(sigma_mu .+ sigma_sd .* sigma_z)
    z[axes(PHI, 2)] .~ Normal.(0, 1)
    return PHI * (hsgp_grouped_sqrt_spd(lambda, sigma, rho) .* z)
end
    ),
    car_icar = :(
car_icar(area, from, to) = begin
    graph = car_graph(area, from, to)
    sigma ~ HalfNormal(1)
    phi[1:graph.n_struct] ~ ICAR(graph.node1, graph.node2)
    cs = cumsum(vcat(0.0, phi))
    phi_sums = cs[graph.comp_start .+ graph.comp_size] .- cs[graph.comp_start]
    phi_sums .~ Normal.(0, 0.001 .* graph.comp_size)
    effects = sigma .* vcat(phi, 0.0)[graph.struct_pos]
    return effects[graph.area]
end
    ),
    car_icar_scaled = :(
car_icar_scaled(area, from, to) = begin
    graph = car_graph(area, from, to)
    sigma ~ HalfNormal(1)
    theta[1:graph.n_island] .~ Normal.(0, 1)
    phi[1:graph.n_struct] ~ ICAR(graph.node1, graph.node2)
    cs = cumsum(vcat(0.0, phi))
    phi_sums = cs[graph.comp_start .+ graph.comp_size] .- cs[graph.comp_start]
    phi_sums .~ Normal.(0, 0.001 .* graph.comp_size)
    field = vcat(phi, 0.0)[graph.struct_pos]
    islands = vcat(theta, 0.0)[graph.island_pos]
    effects = sigma .* (sqrt.(graph.inv_scale) .* field .+ islands)
    return effects[graph.area]
end
    ),
    car_bym2 = :(
car_bym2(area, from, to) = begin
    graph = car_graph(area, from, to)
    sigma ~ HalfNormal(1)
    rho ~ Beta(0.5, 0.5)
    theta[1:graph.n_nodes] .~ Normal.(0, 1)
    phi[1:graph.n_struct] ~ ICAR(graph.node1, graph.node2)
    cs = cumsum(vcat(0.0, phi))
    phi_sums = cs[graph.comp_start .+ graph.comp_size] .- cs[graph.comp_start]
    phi_sums .~ Normal.(0, 0.001 .* graph.comp_size)
    field = vcat(phi, 0.0)[graph.struct_pos]
    effects = sigma .* (sqrt(rho) .* sqrt.(graph.inv_scale) .* field .+
        sqrt.(1 .- rho .* graph.is_struct) .* theta)
    return effects[graph.area]
end
    ),
    monotonic = :(
monotonic(c, zeta) = begin
    return cumsum(vcat(0.0, zeta))[c]
end
    ),
    differenced_ar1 = :(
differenced_ar1(beta, sigma, T) = begin
    @scan begin
        level[1] = 0.0
        increment[1] = 0.0
        for t in 2:T
            z ~ Normal(0, 1)
            increment[t] = beta * increment[t - 1] + sigma * z
            level[t] = level[t - 1] + increment[t]
        end
    end
    return level
end
    ),
    r2d2_coefs = :(
r2d2_coefs(X, alpha) = begin
    R2 ~ Beta(1, 1)
    phi ~ Dirichlet(alpha)
    tau ~ HalfNormal(1)
    varx = var.(eachcol(X))
    b[axes(X, 2)] .~ Normal.(0, sqrt.(phi .* R2 .* tau^2 ./ varx))
    return b
end
    ),
    horseshoe_coefs = :(
horseshoe_coefs(X) = begin
    tau ~ HalfCauchy(1)
    lambda[axes(X, 2)] .~ HalfCauchy.(1)
    z[axes(X, 2)] .~ Normal.(0, 1)
    return z .* lambda .* tau
end
    ),
    varying_coefs = :(
varying_coefs(g) = begin
    sd ~ HalfNormal(1)
    z[levels(g)] .~ Normal.(0, 1)
    return sd .* z
end
    ),
    varying_coefs_correlated = :(
varying_coefs_correlated(g, K) = begin
    sd[1:K] .~ HalfNormal.(1)
    L ~ LKJCholesky(K, 1.0)
    z[levels(g), 1:K] .~ Normal.(0, 1)
    return z * (sd .* L)'
end
    ),
    varying_coefs_centered = :(
varying_coefs_centered(g) = begin
    sd ~ HalfNormal(1)
    c[levels(g)] .~ Normal.(0, sd)
    return c
end
    ),
    varying_coefs_centered_correlated = :(
varying_coefs_centered_correlated(g, K) = begin
    sd[1:K] .~ HalfNormal.(1)
    L ~ LKJCholesky(K, 1.0)
    F = sd .* L
    eachrow(c[levels(g), 1:K]) .~ MvNormalCholesky(zeros(K), F)
    return c
end
    ),
    varying_stratified = :(
varying_stratified(g, s) = begin
    sd[levels(s)] .~ HalfNormal.(1)
    z[levels(g)] .~ Normal.(0, 1)
    return sd[s] .* z[g]
end
    ),
    varying_stratified_correlated = :(
varying_stratified_correlated(g, s, K) = begin
    sd[levels(s), 1:K] .~ HalfNormal.(1)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, 1.0)
    end
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        b[i, 1:K] = (sd[s[i], :] .* L[s[i]]) * z[g[i], :]
    end
    return b
end
    ),
)

"""
    rkppl_model(name::Symbol)
    rkppl_model(rk::RKBRMI) -> ReactiveKernelsPPL.RKPPLModel

Return a BRM-owned statistical submodel by name, or the captured RKPPL source
of an existing RK backend. Load ReactiveKernels and ReactiveKernelsPPL first.
The first lookup of a catalogue name constructs that submodel. Later lookups
return the same value. Treat its syntax as read-only.

Available names: `:varying_coefs`, `:varying_coefs_correlated`,
`:varying_coefs_centered`, `:varying_coefs_centered_correlated`,
`:varying_stratified`, `:varying_stratified_correlated`, `:horseshoe_coefs`,
`:r2d2_coefs`, `:penalized_smooth`, `:t2_smooth`, `:hsgp_effect`,
`:hsgp_periodic_effect`, `:hsgp_grouped_effect`, `:car_icar`,
`:car_icar_scaled`, `:car_bym2`, `:monotonic`, `:differenced_ar1` and
`:ordered_logistic`. Their data come from
`StatisticalPreparation` (`tps_basis`, `cr_basis`, `t2_basis`, `hsgp_basis`,
`hsgp_periodic_basis`).

`:differenced_ar1` takes the number of steps as its third argument
(`r ~ rkppl_model(:differenced_ar1)(beta, sigma, T)`), and
`:ordered_logistic` the number of categories as its second
(`y ~ rkppl_model(:ordered_logistic)(eta, K)`, with the response bound as `y`).
ReactiveKernelsPPL 0.2 reads a submodel as Julia reads a function and infers
neither from the response.

`r ~ rkppl_model(:car_icar)(area, from, to)`, `:car_icar_scaled` and
`:car_bym2` are the areal field of BRM's `car(area; edges=(from, to),
type=:icar | :bym2)` term (`:car_icar_scaled` is `type=:icar, scaled=true`) over
raw labels: each row's area in `area`, one neighbour pair per entry of `from`
and `to`. They prepare the graph in the model with
`StatisticalPreparation.car_graph` and return each row's effect:
`sigma * phi[area]` (ICAR), `sigma * (phi / sqrt(s_c))[area]` (scaled ICAR), or
`sigma * (sqrt(rho / s_c) * phi + sqrt(1 - rho) * theta)[area]` (BYM2, with
`s_c` the area's component scaling factor and `theta` standard-normal area
noise). `phi ~ ICAR(node1, node2)` covers the areas with neighbours, with one
soft sum-to-zero `sum(phi_c) ~ Normal(0, 0.001 * n_c)` per connected
component; an island reads 0 under ICAR and `sigma * theta` under scaled ICAR
(one standard-normal `theta` per island) and BYM2. Priors:
`sigma ~ HalfNormal(1)`, `rho ~ Beta(0.5, 0.5)`. The graph's areas are the
labels of `area`, `from` and `to`. Lowering them needs ReactiveKernelsPPL
0.1.145. `jax_source` does not translate a model that calls them yet (their
field sizes are read from the graph the model prepares); the same statements
over `car_graph`'s fields bound as data give the same densities and translate,
and they also take `car_graph`'s `nodes`.

The backend overload captures its retained emitted declarations with
their submodels, callable bindings and kernel definitions. It is
cached once per emitted program and shared by replays that share that program.
Treat the returned model and its source as read-only.

This is unbound source, not the backend's executable kernel or fitted binding.
Use [`rk_bound_plan`](@ref) for observation roles, bound data and frozen
preprocessing. Capturing the source neither binds data nor changes the fit.
"""
function rkppl_model end

"""
    rk_model(name::Symbol)

Return a BRM-owned native statistical KernelSpec after loading ReactiveKernels
and ReactiveKernelsPPL. Available models: `:gp_exp_quad_cov`, `:gp_periodic_cov`
and `:dual_hsgp`. Covariance graphs compose into authored RK/RKPPL models;
`StatisticalPreparation` provides the matching covariance call wrappers.
The dual HSGP preserves its 44 packed coordinates, live partial centeredness,
LogNormal(0,4) hyperpriors, standard-normal weights and normalized likelihood.
"""
function rk_model end

# Shared numerical graphs over statistical values. Statistical components
# that allocate parameters are emitted as submodels (`rk_components.jl`).
const _BRM_STATISTICAL_VALUES = (
    brm_multinomial_cell = :(
function brm_multinomial_cell(row, columns, totals, probs)
    total = totals isa Integer ? totals : totals[row]
    score = BayesianRegressionModels.loggamma(total + 1)
    for category in eachindex(columns)
        count = columns[category][row]
        mass = count == 0 ? zero(probs[category]) : count * log(probs[category])
        score += mass - BayesianRegressionModels.loggamma(count + 1)
    end
    return score
end),

    brm_multinomial_scores = :(
brm_multinomial_scores(cell, count_columns, trials, probabilities) = begin
    pointwise = ReactiveKernels.plate(eachindex(first(count_columns))) do row
        cell(row, count_columns, trials, probabilities)
    end
    return pointwise
end),

    # The anchors' own source (`preparation_numeric.jl`), not a call of their
    # Julia helpers, so RK sees and translates it.
    brm_covariate_mean = :(
brm_covariate_mean(values) = begin
    mean = $(_brm_fit_kernel_body(_BRM_FIT_MEAN_BODY; transform=:center))
    return mean
end),

    brm_covariate_sd = :(
brm_covariate_sd(values) = begin
    scale = $(_brm_fit_kernel_body(_BRM_FIT_ZSCALE_BODY, :fitted_scale))
    return scale
end),

    brm_covariate_var = :(
brm_covariate_var(values) = begin
    variance = BayesianRegressionModels._brm_covariate_var(values)
    return variance
end),

    brm_monotonic_counts = :(
brm_monotonic_counts(values) = begin
    frequencies = BayesianRegressionModels._brm_monotonic_counts(values)
    return frequencies
end),

    brm_matrix_column = :(
brm_matrix_column(inputs, column) = begin
    matrix = only(inputs)
    values = Int.(matrix[:, column])
    return values
end
    ),
    # A partly missing column arrives as its values and its presence mask
    # (`_rk_presence_columns`): the entries are read only where it is `true`.
    brm_covariate_observed = :(
brm_covariate_observed(values, present) = begin
    observed = Float64.(values[present])
    return observed
end
    ),
    brm_training_covariate = :(
brm_training_covariate(values, present) = begin
    training = ifelse.(present, values, missing)
    return training
end
    ),
    brm_observed_outputs = :(
brm_observed_outputs(values) = begin
    observed = Float64.(collect(skipmissing(values)))
    return observed
end
    ),
    brm_covariate_observed_rows = :(
brm_covariate_observed_rows(present) = begin
    rows = findall(present)
    return rows
end
    ),
    brm_covariate_missing_rows = :(
brm_covariate_missing_rows(present) = begin
    rows = findall(!, present)
    return rows
end
    ),
    # The missing entries of `mi(x)::shares(total, rows)` (cell_total_coordinates.jl).
    brm_covariate_total_rows = :(
brm_covariate_total_rows(values, present, group, cells, totals) = begin
    rows = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).ordered
    return rows
end
    ),
    brm_covariate_total_free_rows = :(
brm_covariate_total_free_rows(values, present, group, cells, totals) = begin
    rows = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).free
    return rows
end
    ),
    brm_covariate_total_grouped_rows = :(
brm_covariate_total_grouped_rows(values, present, group, cells, totals) = begin
    rows = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).grouped
    return rows
end
    ),
    brm_covariate_total_ends = :(
brm_covariate_total_ends(values, present, group, cells, totals) = begin
    ends = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).ends
    return ends
end
    ),
    brm_covariate_total_residuals = :(
brm_covariate_total_residuals(values, present, group, cells, totals) = begin
    residuals = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).residuals
    return residuals
end
    ),
    brm_covariate_total_coordinates = :(
brm_covariate_total_coordinates(values, present, group, cells, totals) = begin
    coordinates = BayesianRegressionModels._brm_totals_layout(values, present, group, cells, totals).coordinates
    return coordinates
end
    ),
    brm_structured_inputs = :(
function brm_structured_inputs(prepared_inputs, indices)
    prepared = only(prepared_inputs)
    fields = map((field, index) -> merge(field, (; idx=index)), prepared.state.fields, indices)
    state = merge(prepared.state, (; fields))
    return [BayesianRegressionModels._BRMPreparedTerm(prepared.callable,
        prepared.source, state, prepared.dependencies)]
end
    ),
    brm_factor_dummy = :(
brm_factor_dummy(values, level) = begin
    dummy = ReactiveKernels.plate(values) do value
        1.0 * isequal(value, level)
    end
    return dummy
end
    ),
    brm_prepared_indices = :(
brm_prepared_indices(values, level_values) = begin
    indices = ReactiveKernels.plate(values) do value
        Int(findfirst(isequal(value), level_values))
    end
    return indices
end
    ),
    # `coarsened` ordinal evidence's lower codes for RKPPL's open-below
    # interval `(code - 1, upper]`: each label's position minus one.
    brm_prepared_indices_below = :(
brm_prepared_indices_below(values, level_values) = begin
    indices = ReactiveKernels.plate(values) do value
        Int(findfirst(isequal(value), level_values)) - 1
    end
    return indices
end
    ),
    # Each value's position among sorted levels (a `car` graph's node labels),
    # by binary search: `O(n log m)`, where `brm_prepared_indices` compares
    # every value with every level.
    brm_sorted_positions = :(
brm_sorted_positions(values, sorted_levels) = begin
    positions = ReactiveKernels.plate(values) do value
        BayesianRegressionModels._brm_sorted_position(sorted_levels, value)
    end
    return positions
end
    ),
    # Each row's group or step position in a `cdar` walk's fitted levels.
    brm_walk_positions = :(
brm_walk_positions(values, sorted_levels) = begin
    positions = ReactiveKernels.plate(values) do value
        BayesianRegressionModels._brm_walk_position(sorted_levels, value)
    end
    return positions
end
    ),
    # A generated column of positions, read as positions by a data-only call,
    # so a gather by it reads a model-level vector; no literal of its range.
    brm_positions = :(
brm_positions(values) = begin
    positions = ReactiveKernels.plate(values) do value
        Int(value)
    end
    return positions
end
    ),
    # A generated column of numbers, read by a data-only call, so a broadcast
    # against a model-level vector reads a model-level vector.
    brm_values = :(
brm_values(values) = begin
    numbers = ReactiveKernels.plate(values) do value
        1.0 * value
    end
    return numbers
end
    ),
    # An HSGP `rows=` column as the 0/1 rows its basis carries.
    brm_hsgp_row_mask = :(
brm_hsgp_row_mask(values) = begin
    mask = ReactiveKernels.plate(values) do value
        1.0 * !iszero(value)
    end
    return mask
end
    ),
    # An axis only `rows=`-masked HSGP terms read: a row no mask carries may
    # hold `missing`, read as an inert 0.0 since its basis row is zeroed.
    brm_hsgp_masked_axis = :(
brm_hsgp_masked_axis(values) = begin
    axis = Float64.(coalesce.(values, 0.0))
    return axis
end
    ),
    # A completed covariate's geometry: its observed values on the covariate's
    # rows (0.0 at a missing row), and each row's position in
    # `vcat(observed_component, missing)`: its own row when observed, else its
    # missing entry's after the rows. The completion
    # `vcat(observed_component, missing)[order]` reads a drawn entry only at a
    # missing row.
    brm_covariate_geometry = :(
brm_covariate_geometry(observed, observed_rows, missing_rows) = begin
    n = length(observed_rows) + length(missing_rows)
    rows = 1:n
    observed_by_row = Dict(zip(observed_rows, observed))
    missing_by_row = Dict(zip(missing_rows, eachindex(missing_rows)))
    observed_component = ReactiveKernels.plate(rows) do row
        get(observed_by_row, row, 0.0)
    end
    order = ReactiveKernels.plate(rows) do row
        haskey(missing_by_row, row) ? n + missing_by_row[row] : row
    end
    return (observed_component, order)
end
    ),
    brm_r2d2m2_scale = :(
brm_r2d2m2_scale(reference, phi, r2, share, variance) = begin
    allocated = phi[share] * r2
    residual = (1.0 - r2) * variance
    ratio = allocated / residual
    return reference * sqrt(ratio)
end
    ),
    # An observed row reads its observed value and a missing row its drawn
    # entry: ReactiveKernels computes a gather at the rows read and a `vcat`
    # operand by operand at the rows read, so a cell on an observed row reads
    # no drawn entry. The `vcat` is its own statement: a gather whose source is
    # an inline call has no row form and is computed whole.
    brm_completed_covariate = :(
brm_completed_covariate(observed, missing, order) = begin
    stacked = vcat(observed, missing)
    completed = stacked[order]
    return completed
end
    ),
    # A non-centered completion's grouped entries, one per entry: each reads
    # its group's coordinates through the shared index array `entry_coords`, so
    # a cell reading an entry reads its group's (reactivekernels-use §4i).
    brm_grouped_shares_local = :(
brm_grouped_shares_local(z, entry_ids, entry_coords, entry_slot, entry_total) = begin
    values = ReactiveKernels.plate(entry_ids) do e
        BayesianRegressionModels._brm_share_value(z[entry_coords[e]], entry_slot[e],
            entry_total[e])
    end
    return values
end
    ),
    brm_lower_grouped_local = :(
brm_lower_grouped_local(z, entry_ids, entry_group, entry_slot,
        group_ids, group_coords, group_entries, residuals, lo) = begin
    group_values = ReactiveKernels.plate(group_ids) do k
        BayesianRegressionModels._brm_shares_values(z[group_coords[k]],
            residuals[k], lo[group_entries[k]])
    end
    values = ReactiveKernels.plate(entry_ids) do e
        group_value = group_values[entry_group[e]]
        entry::Float64 = group_value[entry_slot[e]]
        entry
    end
    return values
end
    ),
    # The data of a separated car field's shared-value map, computed once
    # at binding, and its graph-visible row form.
    brm_car_shared_rows = :(
function brm_car_shared_rows(last)
    return BayesianRegressionModels._brm_car_shared_rows(last)
end
    ),
    brm_car_shared_coefficients = :(
function brm_car_shared_coefficients(last, scale, weight)
    return BayesianRegressionModels._brm_car_shared_coefficients(last, scale, weight)
end
    ),
    brm_car_shared_local = :(
brm_car_shared_local(w, rows, coefficients, row_ids) = begin
    values = ReactiveKernels.plate(row_ids) do j
        sum(w[rows[j]] .* coefficients[j])
    end
    return values
end
    ),
    # An ordinary whole-value contrast composes with whole-value smooths.
    # Reuse the statistical model's law rather than maintaining a second one.
    brm_monotonic_contrast = let definition = deepcopy(_BRM_STATISTICAL_MODELS.monotonic)
        first(definition.args).args[1] = :brm_monotonic_contrast
        Expr(:function, definition.args...)
    end,
)

# The docstrings of those graphs, by the same names: what each computes, for a
# reader of the emitted program or its Python/JAX module.
const _BRM_STATISTICAL_VALUE_DOCS = (
    brm_multinomial_cell = @_rk_definition_doc("""
        The multinomial log probability of one row.

        `columns[k][row]` is the row's count in category `k`, `totals` its number of
        trials (one integer for all rows, or one per row) and `probs` the category
        probabilities: `loggamma(total + 1) + sum(count * log(p) - loggamma(count + 1))`."""),
    brm_multinomial_scores = @_rk_definition_doc("""
        Each row's multinomial log probability, `cell(row, count_columns, trials, probabilities)`
        over the rows of the count columns."""),
    brm_covariate_mean = @_rk_definition_doc("""
        The mean of the training values that a `center(x)` term subtracts.

        Raises an error for no values or a non-finite value."""),
    brm_covariate_sd = @_rk_definition_doc("""
        The sample standard deviation of the training values that a `zscale(x)` term divides by.

        Raises an error for fewer than two values or a non-finite value."""),
    brm_covariate_var = @_rk_definition_doc("""
        The sample variance of a covariate's training values, by which an R2D2 budget allocates."""),
    brm_monotonic_counts = @_rk_definition_doc("""
        The number of training rows at each ordinal level, in the order of the fitted contrast."""),
    brm_matrix_column = @_rk_definition_doc("""
        Column `column` of the single prepared matrix in `inputs`, as integers."""),
    brm_covariate_observed = @_rk_definition_doc("""
        The observed entries of a partly missing covariate: `values` where `present` is true."""),
    brm_training_covariate = @_rk_definition_doc("""
        Restore the training gaps before evaluating a whole-array assignment."""),
    brm_observed_outputs = @_rk_definition_doc("""
        The known outputs of a whole-array assignment evaluated on the training data with gaps."""),
    brm_covariate_observed_rows = @_rk_definition_doc("""
        The rows at which a partly missing covariate is observed (`present` is true)."""),
    brm_covariate_missing_rows = @_rk_definition_doc("""
        The rows at which a partly missing covariate is missing (`present` is false)."""),
    brm_covariate_total_rows = @_rk_definition_doc("""
        The missing rows of an `mi(x)::shares(total, rows)` covariate, free rows first and then
        the rows of each group with a known total."""),
    brm_covariate_total_free_rows = @_rk_definition_doc("""
        The missing rows of an `mi(x)::shares(total, rows)` covariate that no known total constrains."""),
    brm_covariate_total_grouped_rows = @_rk_definition_doc("""
        The missing rows of an `mi(x)::shares(total, rows)` covariate that belong to a group with a
        known total, group after group."""),
    brm_covariate_total_ends = @_rk_definition_doc("""
        The last position of each group among the grouped missing entries of an
        `mi(x)::shares(total, rows)` covariate."""),
    brm_covariate_total_residuals = @_rk_definition_doc("""
        Each group's known total minus its observed entries: the amount its missing entries share."""),
    brm_covariate_total_coordinates = @_rk_definition_doc("""
        The coordinate axis of the grouped missing entries of an `mi(x)::shares(total, rows)`
        covariate: `K - 1` coordinates for a group of `K` entries."""),
    brm_structured_inputs = @_rk_definition_doc("""
        A structured term's prepared input with each field's row indices set to `indices`."""),
    brm_factor_dummy = @_rk_definition_doc("""
        The indicator column of one factor level: `1.0` where `values` equals `level`, else `0.0`."""),
    brm_prepared_indices = @_rk_definition_doc("""
        Each value's position (1-based) in `level_values`: the level codes of a grouping or factor."""),
    brm_prepared_indices_below = @_rk_definition_doc("""
        Each value's position (1-based) in `level_values`, minus one: the open lower end of a
        `coarsened` ordinal row's category range."""),
    brm_sorted_positions = @_rk_definition_doc("""
        Each value's position among the sorted levels `sorted_levels`, by binary search (`car` node labels)."""),
    brm_walk_positions = @_rk_definition_doc("""
        Each value's position among a `cdar` walk's sorted fitted groups or steps `sorted_levels`, by binary search."""),
    brm_positions = @_rk_definition_doc("""
        A generated column of positions, as integers."""),
    brm_values = @_rk_definition_doc("""
        A generated column of numbers, as floating-point values."""),
    brm_hsgp_row_mask = @_rk_definition_doc("""
        An HSGP `rows=` column as a 0/1 mask: `1.0` where the term applies to the row."""),
    brm_hsgp_masked_axis = @_rk_definition_doc("""
        An HSGP input axis with missing entries read as `0.0`; the `rows=` mask zeroes those rows' basis."""),
    brm_covariate_geometry = @_rk_definition_doc("""
        The layout of a completed covariate.

        Returns `(observed_component, order)`: the observed values on the covariate's rows
        (`0.0` at a missing row), and each row's position in `vcat(observed_component, missing)`,
        its own row when observed and its missing entry's (after the rows) when missing."""),
    brm_r2d2m2_scale = @_rk_definition_doc("""
        One effect's prior scale under an R2D2M2 prior.

        `reference * sqrt(phi[share] * r2 / ((1 - r2) * variance))`: the effect's share `phi[share]`
        of the explained variance `r2`, relative to the residual variance."""),
    brm_completed_covariate = @_rk_definition_doc("""
        A partly missing covariate with its missing entries filled in: `vcat(observed, missing)[order]`,
        so an observed row reads its observed value and a missing row its drawn entry."""),
    brm_grouped_shares_local = @_rk_definition_doc("""
        The grouped missing entries of an `mi(x)::shares(...)` covariate, one per entry.

        Each entry is its slot's share of its group's total, from its group's coordinates `z[entry_coords[e]]`."""),
    brm_lower_grouped_local = @_rk_definition_doc("""
        The grouped missing entries of an `mi(x)::shares(...)` covariate with lower bounds `lo`.

        Group `k`'s coordinates `z[group_coords[k]]` give its entries, which add up to its residual
        `residuals[k]` and lie above their lower bounds; the result has one value per entry."""),
    brm_car_shared_rows = @_rk_definition_doc("""
        Each shared value of a separated `car` field as a row of the original linear map
        (the indices it reads)."""),
    brm_car_shared_coefficients = @_rk_definition_doc("""
        The coefficients of each shared value's row of a separated `car` field."""),
    brm_car_shared_local = @_rk_definition_doc("""
        The shared values of a separated `car` field: `sum(w[rows[j]] .* coefficients[j])` for each row `j`."""),
    brm_monotonic_contrast = @_rk_definition_doc("""
        A monotonic effect's contrast: `cumsum(vcat(0.0, zeta))[c]` for the ordinal codes `c`
        and the simplex of increments `zeta`."""),
)
