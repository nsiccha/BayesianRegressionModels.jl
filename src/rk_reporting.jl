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

# Each submodel owns a nested NamedTuple. RKPPL stacks vectors by column
# and stores one matrix per draw. Preserve that distinction at every level.
_rk_draw_at(values::NamedTuple, i) = map(x -> _rk_draw_at(x, i), values)
_rk_draw_at(values, i) = _brm_cut_draw(values, i)

function _rk_report_margins(record)
    map(record.margins, record.margin_keys) do (predictor, coefficient), key
        (; predictor, coefficient, level=length(key) == 3 ? last(key) : nothing)
    end
end

"""
    brm_population_effect_draws(rk::RKBRMI, draws, names, predictor; coefficient=nothing)
    brm_population_effect_draws(rk::RKBRMI, restored::NamedTuple, predictor; coefficient=nothing)

Read the population coefficients of the linear predictor `predictor` by name,
from named rows of unconstrained RK draws or the result of
[`rk_restore_draws`](@ref). Returns

- `coefficients` — the coefficient names, in the order and spelling of
  [`popcoefnames`](@ref).
- `columns[i]` — the `coefficient` name and selectable `term` for `draws[:, i]`.
  For a factor, `level` is the fitted category and `reference_level` is the
  category it is compared with, or `nothing` for cell means. Both fields are
  `nothing` for columns without a single factor level.
- `draws` — draws × coefficients, on the predictor's own scale (the log scale
  for `log(lambda) ~ …`).
- `link`, `inverse_link` — the predictor's link and its inverse, `identity`
  without one.

`predictor` is the name inside the link: `:lambda` for `log(lambda) ~ …`. A
coefficient with a `Horseshoe` prior is the product of its standardized draw and
its scales, and `mo_c` is the coefficient of `mo(c)`. The plan records
coefficient order when it builds the predictor, including columns computed
from data. Reporting uses this order without running the assignments again.
`coefficient` selects one coefficient by its name, or all coefficients of a
factor by its term. For example, with `mu ~ 0 + g`, find the column for the
category `"z"` by its fitted value, even if the category order changes.

```julia
r = brm_population_effect_draws(rk, restored, :mu; coefficient=:g)
i = only(findall(c -> isequal(c.level, "z"), r.columns))
r.draws[:, i]
```
"""
function brm_population_effect_draws(rk::RKBRMI, draws::AbstractMatrix, names,
                                     predictor::Symbol; kwargs...)
    order = _rk_draw_order(rk, draws, names, "brm_population_effect_draws")
    brm_population_effect_draws(rk, rk_restore_draws(rk, permutedims(view(draws, :, order))),
                                predictor; kwargs...)
end

function brm_population_effect_draws(rk::RKBRMI, restored::NamedTuple, predictor::Symbol;
                                     coefficient::Union{Nothing,Symbol}=nothing)
    entries = [lp for lp in linear_predictors(brm_source(rk)) if lp.name === predictor]
    isempty(entries) && throw(ArgumentError(
        "brm_population_effect_draws: the model has no linear predictor `$predictor`; it has " *
        "$(Tuple(lp.name for lp in linear_predictors(brm_source(rk))))"))
    link = first(entries).link_lhs_fn
    planned = [p for p in _rk_regression(rk.plan).predictors if p.name === predictor]
    order = isempty(planned) ? Symbol[] : only(planned).coefficient_order
    positions = Dict(label => i for (i, label) in enumerate(order))
    # Each coefficient by its name and the term it belongs to. Its value is
    # `factor` times the product of the restored entries `reads`.
    found = NamedTuple[]
    add!(name, term, reads...; factor=1.0, level=nothing, reference_level=nothing) =
        push!(found, (; name, term, reads, factor, level, reference_level))
    for r in _rk_coordinate_records(rk; adaptive=true)
        get(r, :predictor, nothing) === predictor || continue
        if r.kind === :population
            label = _rk_public_coefficient(r.coefficient, predictor, order)
            add!(label, label, (r.declaration, get(r, :index, ())))
        elseif r.kind === :population_block
            reference_level = _brm_transport_level(r.reference_level)
            for (i, label) in enumerate(r.labels)
                add!(label, r.coefficient, (r.declaration, (i,));
                     level=_brm_transport_level(r.level_values[i]), reference_level)
            end
        elseif r.kind === :monotonic && r.beta
            label = Symbol(r.head, :_, r.source)
            declaration = something(get(r, :beta_declaration, nothing),
                                    Symbol(r.declaration, ".beta"))
            add!(label, label, (declaration, get(r, :beta_index, ())))
        elseif r.kind === :horseshoe
            parts = (Symbol(r.declaration, ".", part) for part in values(r.locals))
            add!(r.coefficient, r.coefficient,
                 ((part, ()) for part in (parts..., r.global_scale))...; factor=r.ratio)
        end
    end
    rank(entry) = get(positions, entry.name, length(order) + 1)
    sort!(found; by=rank)
    allunique(e.name for e in found) || throw(ArgumentError(
        "brm_population_effect_draws: two coefficients of `$predictor` share a name: " *
        "$(Tuple(e.name for e in found))"))
    if isnothing(coefficient)
        lacking = setdiff(order, (e.name for e in found))
        isempty(lacking) || throw(ArgumentError(
            "brm_population_effect_draws: the draws hold no value for $(Tuple(lacking)) of " *
            "`$predictor`; `coefficient=` reads the others one by one"))
    else
        selected = filter(e -> coefficient in (e.name, e.term), found)
        isempty(selected) && throw(ArgumentError(
            "brm_population_effect_draws: `$coefficient` is no population coefficient of " *
            "`$predictor` with draws; it has $(Tuple(e.name for e in found))"))
        found = selected
    end
    roots = Set(Symbol(first(split(String(declaration), '.')))
                for e in found for (declaration, _) in e.reads)
    selected = (; (k => v for (k, v) in pairs(restored) if k in roots)...)
    n = _rk_restored_draw_count(restored)
    out = Matrix{Float64}(undef, n, length(found))
    for i in 1:n
        draw = _rk_draw_at(selected, i)
        for (j, e) in enumerate(found)
            out[i, j] = e.factor * prod(_brm_rk_declaration_value(draw, declaration)[index...]
                                        for (declaration, index) in e.reads)
        end
    end
    columns = [(; coefficient=e.name, e.term, e.level, e.reference_level) for e in found]
    (; predictor, coefficients=Symbol[e.name for e in found], draws=out, link,
       inverse_link=InverseFunctions.inverse(link), columns)
end

# The label of `popcoefnames` for a recorded coefficient. The latent column of
# `ar(t)` is recorded under its emitted name, `ar_<predictor>_<t>`.
function _rk_public_coefficient(coefficient::Symbol, predictor::Symbol, labels)
    label = Symbol(replace(String(coefficient), "ar_$(predictor)_" => "ar_"; count=1))
    coefficient in labels || !(label in labels) ? coefficient : label
end

# The last axis of a restored array runs over the draws; a matrix parameter is
# one matrix per draw.
_rk_restored_draw_count(values::NamedTuple) = isempty(values) ? 0 :
    _rk_restored_draw_count(first(values))
_rk_restored_draw_count(values::AbstractArray) = size(values, ndims(values))

function _rk_report_blocks(rk)
    records = _rk_coordinate_records(rk; adaptive=true)
    any(r -> r.kind === :ranef_completion, records) && throw(ArgumentError(
        "RK reporting does not yet reconstruct completed random-effect blocks"))
    any(m -> !isempty(_rk_adaptive_records(m)), _rk_adaptive_members(rk)) &&
        throw(ArgumentError("RK reporting cannot combine member-specific random effects"))
    _rk_adaptive_records(rk)
end

"""
    brm_ranef_draws(rk::RKBRMI, draws, names; id=nothing, group=nothing)
    brm_ranef_draws(rk::RKBRMI, restored::NamedTuple; id=nothing, group=nothing)

Read per-level deviations, SDs and correlations from named rows of
unconstrained RK draws or the result of [`rk_restore_draws`](@ref). Each
entry has the same axes as the Stan reader. `binding` and `family` refer
to the RK block and its kind. Fitted levels and margin order are taken from
the emitting model. R2D2 scales and completed blocks are unsupported.
"""
function brm_ranef_draws(rk::RKBRMI, draws::AbstractMatrix, names; kwargs...)
    order = _rk_draw_order(rk, draws, names, "brm_ranef_draws")
    brm_ranef_draws(rk, rk_restore_draws(rk, permutedims(view(draws, :, order))); kwargs...)
end

function brm_ranef_draws(rk::RKBRMI, restored::NamedTuple;
        id::Union{Nothing,Symbol}=nothing, group::Union{Nothing,Symbol}=nothing)
    out = NamedTuple[]
    links = Dict(lp.name => lp.link_lhs_fn for lp in linear_predictors(brm_source(rk)))
    blocks = NamedTuple[]
    for record in _rk_report_blocks(rk)
        _brm_ranef_draws_selects(record, id, group) || continue
        record.kind === :r2d2_ranef && throw(ArgumentError(
            "brm_ranef_draws: `$(record.group)` uses derived R2D2 scales"))
        r = _brm_rk_start_record(rk, record)
        margins = collect(_rk_report_margins(r))
        link = [links[m.predictor] for m in margins]
        levels = _rk_adaptive_levels(rk, r)
        K, G = length(margins), length(levels)
        z = _brm_rk_declaration_value(restored, r.z)
        n = size(z, ndims(z))
        n > 0 || throw(ArgumentError("brm_ranef_draws: no draws"))
        strata = get(r, :strata, (nothing,))
        entries = map(enumerate(strata)) do (s, stratum)
            rows = isnothing(stratum) ? (1:G) : findall(==(s), r.level_strata)
            dims = (n, length(rows), K)
            entry = (; binding=_rk_adaptive_binding(r), family=r.bucket_kind,
                group=r.group, id=r.id, by=get(r, :by, nothing), stratum, margins,
                levels=levels[rows], link, inverse_link=InverseFunctions.inverse.(link),
                sd=Matrix{Float64}(undef, n, K), cor=Array{Float64}(undef, n, K, K),
                effects=Array{Float64}(undef, dims),
                level_cor=haskey(r, :level_correlation) ? Array{Float64}(undef, n, G, G) : nothing)
            push!(out, entry)
            (; entry, rows, index=isnothing(stratum) ? nothing : s)
        end
        push!(blocks, (; r, K, G, n, entries))
    end
    isempty(out) && throw(ArgumentError(
        "brm_ranef_draws: no fitted RK block matches id=$id, group=$group"))
    n = first(blocks).n
    all(b -> b.n == n, blocks) || throw(DimensionMismatch(
        "brm_ranef_draws: inconsistent draw counts across random-effect blocks"))
    # Select only the component roots used here. Large unrelated latent fields
    # (including ragged cells) need never be unpacked to read a grouping.
    roots = Set{Symbol}()
    for b in blocks
        union!(roots, _rk_record_roots(b.r))
        _rk_record_roots!(roots, get(b.r, :level_correlation, nothing))
    end
    selected = (; (k=>v for (k,v) in pairs(restored) if k in roots)...)
    for i in 1:n
        values = _rk_draw_at(selected, i)
        for (; r, K, G, entries) in blocks
            effects = _brm_rk_block_effects(values, r, K)
            size(effects) == (G, K) || throw(DimensionMismatch(
                "brm_ranef_draws: expected $G fitted levels and $K margins"))
            for (; entry, rows, index) in entries
                L = _brm_rk_correlation_factor(values, r, K, index)
                scales = _brm_nlme_joint_scale(values, r, K, index)
                entry.sd[i, :] = scales
                entry.cor[i, :, :] = L * L'
                entry.effects[i, :, :] = view(effects, rows, :)
                if !isnothing(entry.level_cor)
                    factor = _brm_rk_level_correlation(values, r)
                    entry.level_cor[i, :, :] = factor * factor'
                end
            end
        end
    end
    out
end
