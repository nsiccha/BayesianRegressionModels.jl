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
