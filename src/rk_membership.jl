# src/rk_membership.jl — per-row component membership of a `MixtureModel`
# response on RKBRMI (todo 1fw7t3n; the SBBRMI form is decision 1l78mxi).
#
# SBBRMI writes `<y>_membership` as a generated quantity. An RK fit writes only
# its unconstrained draws (principle `minimal-fit`), so on RKBRMI the same
# `n x K` matrix is read by replaying those draws through the RK graph BRM
# emits. RKPPL already computes it there: the discrete-latent posterior of the
# component each mixture row sums out (`prepare_discrete_latents`, rkppl-use
# §14 "Discrete latents") is `w_ik f_k(y_i) / sum_j w_ij f_j(y_i)`. BRM computes
# nothing of its own here (principles `rkppl_in_graph`, `brm_emits_rkppl`).

# The heads `MixtureModel` may sit inside on an observation's right-hand side.
const _BRM_RESPONSE_WRAPPERS = (weighted, censored, truncated, interval_censored, coarsened)

# The `MixtureModel` responses of a declaration, in program order, each with
# its component count, read from the observation statements as written.
Base.@nospecializeinfer function _brm_mixture_responses(@nospecialize(brmi::BRMI))
    program = _brm_prepare_program(brmi)
    byname = Dict(operation.name => operation for operation in program.operations)
    found = Pair{Symbol,Int}[]
    for key in program.order
        operation = byname[key]
        operation.role === :observation || continue
        expression = operation.expression
        expression isa ExprColumn || continue
        args = getargs(expression)
        length(args) == 2 || continue
        lhs, family = args
        while family isa ExprColumn && getf(family) in _BRM_RESPONSE_WRAPPERS &&
                !isempty(getargs(family))
            family = first(getargs(family))
        end
        family isa ExprColumn && getf(family) === MixtureModel || continue
        response = _brm_observation_name(lhs)
        isnothing(response) && continue
        components = first(getargs(family))
        push!(found, response => length(components))
    end
    found
end

# The component count of the mixture response `logical`, after checking that
# `role` asks for its membership, the one role an RKBRMI answers here.
function _rk_membership_components(rk::RKBRMI, logical::Symbol, role; prefix)
    role === :membership || throw(ArgumentError(
        "$prefix: on an RKBRMI this reads a `MixtureModel` response's component " *
        "membership: pass `logical=<response>, role=:membership` (got role " *
        "$(repr(role))). Read other graph values per draw with `rk_draw_values`."))
    mixtures = _brm_mixture_responses(brm_source(rk))
    index = findfirst(entry -> first(entry) === logical, mixtures)
    if isnothing(index)
        target = something(_brm_membership_response(logical, mixtures), logical)
        target === logical || throw(ArgumentError(
            "$prefix: `$logical` names the membership of the response `$target`; " *
            "pass `logical=$(repr(target)), role=:membership`"))
        throw(ArgumentError("$prefix: `$logical` is not a `MixtureModel` response " *
            "of this model; its mixture responses are $(Tuple(map(first, mixtures)))"))
    end
    # A replay can condition on the response without binding any values.
    # Such a response has a row count, but no membership probabilities.
    if !(logical in _rk_bound_roles(rk).observed) ||
            get(rk.plan.columns, logical, nothing) isa _BRMAbsentResponse ||
            !haskey(rk_bound_data(rk), logical)
        throw(ArgumentError("$prefix: the mixture response `$logical` holds no observed " *
            "values in this backend, so it has no component membership"))
    end
    last(mixtures[index])
end

_brm_membership_response(name::Symbol, mixtures) = begin
    index = findfirst(entry -> _brm_mixture_membership_name(first(entry)) === name, mixtures)
    isnothing(index) ? nothing : first(mixtures[index])
end

"""
    brm_output(rk::RKBRMI, logical::Symbol; role) -> BRMOutput

The membership output of the `MixtureModel` response `logical` of `rk`: the
same address and meaning as `brm_output(d, logical; role=:membership)` on an
SBBRMI descriptor. `name` is `<logical>_membership`, `dims` is `(n, K)` (rows
of the response × components), `labels` are `component_1 … component_K`, and
`source` and `logical` name the response.

An RK fit writes no generated quantities, so `kind` is `:replayed`: the values
come from replaying unconstrained draws through the RK graph,
[`brm_output_draws`](@ref)`(rk, draws, names; logical, role=:membership)`.
Pass `role=:membership`, the only role answered on an `RKBRMI`; read other
graph values with [`rk_draw_values`](@ref).
"""
function brm_output(rk::RKBRMI, logical::Symbol; role=nothing)
    K = _rk_membership_components(rk, logical, role; prefix="brm_output")
    bound = rk_bound_data(rk)
    dims = (length(bound[logical]), K)
    BRMOutput(_brm_mixture_membership_name(logical), :replayed, :matrix, dims, (;),
        :derived, logical, :membership, nothing, logical,
        [Symbol(:component_, k) for k in 1:K], nothing, nothing, dims)
end

"""
    brm_output_draws(rk::RKBRMI, unconstrained_draws, unconstrained_names;
                     logical, role=:membership)

Each draw's per-row component-membership probabilities of the `MixtureModel`
response `logical`, as a draws × n·K matrix: row `s` holds draw `s`'s `n x K`
matrix in column-major order (row `i`, component `k`), the column order of
SBBRMI's `y_membership.i.k`, so `reshape(M[s, :], n, K)` reads draw `s` on
both backends. Entry `(i, k)` is `w_ik f_k(y_i) / sum_j w_ij f_j(y_i)`; each
row sums to 1. Pass `role=:membership`, the only role answered on an `RKBRMI`.

Input rows are draws of `rk`'s unconstrained coordinates, the only thing an
RK fit writes; `unconstrained_names` names the columns (any order; the
backend's coordinate names, e.g. `coordinate_names(rk.model.layout)`).
The probabilities are computed in the RK graph, by RKPPL's discrete-latent
posterior of the component each row sums out (rkppl-use §14), not stored by
the fit. Requires the ReactiveKernels extension.

Covered: literal, simplex, complementary, expression and per-row weights,
heterogeneous components, and mixtures under `censored`, `truncated`,
`interval_censored` or `weighted`. A censored row weighs each component by its
CDF at or below the lower limit, or by `P(Y >= upper)` at or above the upper
one; an interval-censored row by its interval mass. Truncation and frequency
weights leave the membership unchanged.
"""
function brm_output_draws(rk::RKBRMI, draws::AbstractMatrix, names;
                          logical::Symbol, role=nothing)
    K = _rk_membership_components(rk, logical, role; prefix="brm_output_draws")
    _brm_check_draw_names(draws, names)
    coordinates = Vector{Symbol}(_rk_layout_coordinate_names(rk))
    given = Symbol.(collect(names))
    missing_names = setdiff(coordinates, given)
    extra = setdiff(given, coordinates)
    isempty(missing_names) && isempty(extra) || throw(ArgumentError(
        "brm_output_draws: the draws must name exactly the backend's unconstrained " *
        "coordinates $(Tuple(coordinates)); missing $(Tuple(missing_names)), " *
        "unknown $(Tuple(extra))"))
    order = [findfirst(==(name), given) for name in coordinates]
    read = _rk_membership_reader(rk, logical)
    rows = map(axes(draws, 1)) do s
        P = read(Vector{Float64}(draws[s, order]))
        ndims(P) == 2 && size(P, 2) == K || error(
            "brm_output_draws: internal: RKPPL's membership of `$logical` has size " *
            "$(size(P)); the response has $K components")
        vec(P)
    end
    permutedims(reduce(hcat, rows))
end

# The reader of `response`'s membership at a packed unconstrained point, an
# `n x K` matrix. Implemented by the ReactiveKernels extension.
function _rk_membership_reader end
