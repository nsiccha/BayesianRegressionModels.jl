# The named BRM readers take draws as rows. RK queries read one packed
# point at a time, in layout order. Keep the permutation in that direction
# so interventions can write back into the caller's column order.
function _rk_draw_order(rk, draws, names, caller)
    given = Symbol.(collect(names))
    _brm_check_draw_names(draws, given)
    coordinates = _rk_layout_coordinate_names(rk)
    positions = Dict(name => i for (i, name) in enumerate(given))
    if length(coordinates) != length(given) || !all(haskey(positions, n) for n in coordinates)
        throw(ArgumentError("$caller: the draws must name exactly the backend's unconstrained " *
            "coordinates $(Tuple(coordinates)); missing $(Tuple(setdiff(coordinates, given))), " *
            "unknown $(Tuple(setdiff(given, coordinates)))"))
    end
    [positions[n] for n in coordinates]
end

# RKPPL prepares both parts of the bound program independently of the
# sampler's change of variables. Never subtract an estimated Jacobian.
function _rk_reporting_queries end

"""
    brm_powerscale_inputs(rk::RKBRMI, draws, names)

Evaluate the fitted program's joint log prior and log likelihood for every
row of **unconstrained** RK draws. Pass the column names from
`coordinate_names(rk.model.layout)`, in the order of the columns. The
density components exclude the sampler Jacobian. `variables` selects all
supplied coordinates in that order. Pass the same matrix and names to
[`brm_powerscale_sensitivity`](@ref) to assess those coordinates.

No pointwise or generated columns are required. The model must have
observations.
"""
function brm_powerscale_inputs(rk::RKBRMI, draws::AbstractMatrix, names)
    order = _rk_draw_order(rk, draws, names, "brm_powerscale_inputs")
    d = brm_descriptor(rk)
    any(i -> i.observed, d.inputs) || throw(ArgumentError(
        "brm_powerscale_inputs: the RK model has no observed likelihood to scale"))
    prior, likelihood = _rk_reporting_queries(rk)
    log_prior = Vector{Float64}(undef, size(draws, 1))
    log_lik = similar(log_prior)
    for (i, row) in enumerate(eachrow(draws))
        u = Vector{Float64}(row[order])
        log_prior[i] = prior(u)
        log_lik[i] = likelihood(u)
    end
    (; log_prior, log_lik, variables=Symbol.(collect(names)), descriptor=d)
end

# Match the declaration recorded at emission to the layout by its path.
# In particular, two predictors may share one matrix of coefficients.
_rk_element_name(declaration, index) = isempty(index) ? declaration :
    Symbol(declaration, ".", join(index, "."))

function _rk_report_parameter(rk, declaration)
    matches = [p for p in _rk_layout_parameters(rk) if Symbol(join(p.path, ".")) === declaration]
    length(matches) == 1 || throw(ArgumentError(
        "RK reporting: expected one fitted declaration for `$declaration`"))
    p = only(matches)
    isnothing(p.element_shapes) && prod(p.shape) == p.ncoordinates > 0 ||
        throw(ArgumentError("RK reporting: `$declaration` needs one coordinate per element"))
    p
end

function _rk_report_positions(rk, declaration, index=nothing)
    p = _rk_report_parameter(rk, declaration)
    indices = isnothing(index) ? (Tuple(i) for i in CartesianIndices(p.shape)) : (index,)
    positions = Dict(name => i for (i, name) in enumerate(_rk_layout_coordinate_names(rk)))
    # CartesianIndices preserves rank, even for scalars. Draw columns use
    # one flat position vector in the layout's column-major order.
    vec([positions[_rk_element_name(declaration, i)] for i in indices])
end

# Repeated terms and labels colliding with a population coefficient are
# ambiguous. An HSGP owns only the weights for the purpose of ablation.
function _rk_term_target(rk, predictor, term)
    records = _rk_coordinate_records(rk; adaptive=true, term_starts=true)
    targets = Tuple{Symbol,Union{Nothing,Tuple}}[
        _brm_rk_population_targets(records, predictor, term)...]
    for r in records
        r.kind === :population_block && r.predictor === predictor && r.coefficient === term &&
            push!(targets, (r.declaration, nothing))
    end
    for e in _brm_term_coordinate_entries(brm_source(rk), predictor)
        e.term === term || continue
        for r in records
            r.kind === :term_start && r.predictor === predictor || continue
            _brm_term_full_key(r.term) === _brm_term_full_key(e.value) || continue
            if getf(e.value) === hsgp && any(m -> m.kind === :hsgp &&
                    m.declaration === r.declaration && !m.grouped, records)
                push!(targets, (Symbol(r.declaration, ".beta_raw"), nothing))
            elseif getf(e.value) === mo
                for m in records
                    m.kind === :monotonic && m.predictor === predictor && m.beta &&
                        m.declaration === r.declaration && get(m, :column, nothing) == r.column || continue
                    beta = something(get(m, :beta_declaration, nothing), Symbol(m.declaration, ".beta"))
                    push!(targets, (beta, get(m, :beta_index, ())))
                end
            end
        end
    end
    length(targets) == 1 || throw(ArgumentError("term_draws: `$term` on `$predictor` " *
        "must identify one sampled population term or ungrouped HSGP, found $(length(targets))"))
    only(targets)
end

"""
    term_draws(rk::RKBRMI, draws, names; predictor, term, to=:zero)

Zero one population coefficient, categorical block, monotonic magnitude or
ungrouped HSGP's basis weights. Supply rows of unconstrained RK draws and
their coordinate names. Returns a new matrix in the same order. Only
unbounded, directly sampled coefficients can be zeroed.
"""
function term_draws(rk::RKBRMI, draws::AbstractMatrix, names;
        predictor::Symbol, term::Symbol, to::Symbol=:zero)
    to === :zero || throw(ArgumentError("term_draws: expected to=:zero"))
    order = _rk_draw_order(rk, draws, names, "term_draws")
    target = _rk_term_target(rk, predictor, term)
    positions = _rk_report_positions(rk, target...)
    all(==(:identity), _rk_layout_coordinate_transforms(rk)[positions]) ||
        throw(ArgumentError("term_draws: `$term` is not sampled on an unbounded identity scale"))
    out = Matrix{Float64}(draws)
    out[:, order[positions]] .= 0
    out
end

"""
    parameter_draws(rk::RKBRMI, draws, names; parameter, to)

Set a declared scalar or every entry of a real vector to the constrained
value `to`. Input and output have draws as rows, in the supplied RK
unconstrained column order. The fitted layout maps `to` to sampler space.
"""
function parameter_draws(rk::RKBRMI, draws::AbstractMatrix, names;
        parameter::Symbol, to::Real)
    isfinite(to) || throw(ArgumentError("parameter_draws: expected a finite value"))
    order = _rk_draw_order(rk, draws, names, "parameter_draws")
    any(r -> r.kind in (:scalar, :vector) && r.declaration === parameter,
        _rk_coordinate_records(rk)) || throw(ArgumentError(
        "parameter_draws: `$parameter` is not a sampled top-level parameter"))
    positions = _rk_report_positions(rk, parameter)
    transforms = _rk_layout_coordinate_transforms(rk)[positions]
    all(in((:identity, :exp, :logistic, :interval, :floored, :upper, :bounded)), transforms) ||
        throw(ArgumentError("parameter_draws: `$parameter` has no independent real coordinates"))
    shape = _rk_report_parameter(rk, parameter).shape
    value = isempty(shape) ? Float64(to) : fill(Float64(to), shape)
    point = brm_start(rk, (; parameter => value))
    all(isfinite, point[positions]) || throw(ArgumentError(
        "parameter_draws: `$to` is outside the interior of `$parameter`'s support"))
    out = Matrix{Float64}(draws)
    out[:, order[positions]] .= permutedims(point[positions])
    out
end
