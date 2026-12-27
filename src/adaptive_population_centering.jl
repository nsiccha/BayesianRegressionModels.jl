# ---- Population-coefficient cells (snag adaptive-centrin-fe1c24fa) -----------
#
# A population coefficient whose prior scale is a model parameter has the same
# funnel a random effect has: `beta ~ Normal(m, s)` with `s` sampled. R2D2
# slopes (`sqrt(phi[k] * R2 * tau^2 / var(x_k))`), slopes sharing a sampled
# `s`, and Horseshoe slopes (`lambda_k * tau`) are all of this kind. Adaptive
# centring gives each such coefficient one cell (decision 0ff037u): `c = 1` is
# the coefficient itself, `c = 0` its standardized draw `(beta - m) / s`.
#
# A cell is a one-term, one-level derived-scale block (`R2D2AdaptiveCenteringBlock`,
# `ranef.family === :pop`), so the WarmupHMC extension maps it with the same
# accessors, scoring frame and Enzyme pass as an R2D2 random-effect cell. Its
# `ranef.binding` is the logical predictor and `ranef.group` the coefficient
# label. `offset` holds the prior location `m`, a constant; the scale is the
# emitted model's own expression, compiled to `_AdaptiveLogScale` by the R2D2
# compiler and re-derived on every evaluation. Its inputs are read, never
# transformed.
#
# A coefficient gets no cell when its prior scale is a constant or data (a
# control is then a fixed rescaling of the compiled draw), when it is absorbed
# into exact totals or S2Z (those families own it), or when it is declared with
# bounds (its coordinate is then not the value). The coefficients whose prior
# this file cannot compile are returned as `unsupported`, with the reason, so
# the caller can say which ones keep their emitted frame.

# A prior declaration this file can read for population coefficients: Normal
# laws whose `beta_loc`/`beta_scale` give each coefficient's location and scale.
const _ADAPTIVE_POPULATION_NORMAL = (:_popefs_normal, :_popefs_normal_coefs,
                                     :_sb_cat_normal, :_sb_cat_cells_normal)

function _adaptive_population_declaration(ctx, target::Symbol)
    decls = [d for d in ctx.plan.declarations
             if d.role === :prior && d.target === target]
    length(decls) == 1 ? only(decls) : nothing
end

# The one-coefficient block of population cell `label`.
function _adaptive_population_block(logical, label, carrier, coordinate, target_c,
                                    offset, scale)
    ranef = RanefBlock(logical, :pop, label, nothing, nothing, Any[label], 1, 1,
                       carrier, target_c == 0.0, false)
    R2D2AdaptiveCenteringBlock(ranef, target_c, fill(coordinate, 1, 1), Int[],
                               [scale]; offset=[Float64(offset)])
end

"""
    _adaptive_population_cells(model, unc_names; descriptor) -> (; blocks, unsupported)

The population-coefficient cells of an `SBBRMI` or `GenerativePlan`: one
`R2D2AdaptiveCenteringBlock` per coefficient whose prior scale reads a sampled
parameter, in predictor order and, within a predictor, design-column order and
then categorical-block order. `unsupported` lists `(; predictor, coefficient,
reason)` for coefficients with a sampled-looking prior this resolver cannot
compile; they keep their emitted frame.

Covered emissions:

- numeric `beta_pop` columns under `_popefs_normal` (an explicit
  `effect(lp, x) ~ Normal(m, s)`, or the whole-predictor and joint R2D2 forms,
  whose `beta_scale` is `brm_r2d2_scale(...)`), compiled centred (`target_c = 1`);
- treatment contrasts and cell means of a categorical block under
  `_sb_cat_normal`/`_sb_cat_cells_normal` (an explicit Normal prior, or a joint
  R2D2 decomposition over `:contrasts`), compiled centred;
- Horseshoe columns (`effect(lp, x) ~ Horseshoe(...)`), emitted non-centred as
  `raw * lambda * tau`: the cell is `raw`, with `target_c = 0` and the scale
  `lambda * tau`, where several columns of one predictor share `tau`.
"""
function _adaptive_population_cells(model, unc_names;
                                    descriptor=model isa BRMDescriptor ? model :
                                        brm_descriptor(model))
    d = descriptor
    pos = _ranef_name_positions(unc_names)
    ctx = _adaptive_r2d2_context(model, pos; descriptor=d)
    blocks = R2D2AdaptiveCenteringBlock[]
    unsupported = NamedTuple[]
    brmi = d.plan.parent
    context = Ref{Any}(nothing)
    for entry in _brm_population_effect_entries(brmi)
        logical = entry.logical
        layout = _sb_coefficient_layout(d.plan, logical)
        decl = _adaptive_population_declaration(ctx, entry.block)
        columns = Ref{Any}(nothing)
        column(label) = begin
            isnothing(columns[]) && (columns[] =
                _adaptive_design_columns(d, context, logical))
            get(columns[], label, nothing)
        end
        if !isnothing(decl) && decl.family in _ADAPTIVE_POPULATION_NORMAL
            carrier = _adaptive_population_carrier(d, entry.block)
            isnothing(carrier) && continue
            labels = carrier.labels
            elements = _brm_element_coordinates(carrier, unc_names)
            for (j, label) in enumerate(labels)
                coordinate = _adaptive_population_coordinate(d, logical, label, unc_names)
                coordinate == 0 && continue
                coordinate == elements[j] || error(
                    "BRM adaptive centering: population coefficient `$label` of ",
                    "`$logical` resolves to coordinate $coordinate, but column $j ",
                    "of `$(carrier.name)` is coordinate $(elements[j]).")
                _adaptive_population_cell!(blocks, unsupported, ctx, decl, j,
                    length(labels), logical, label, carrier.name, coordinate,
                    () -> column(label))
            end
        elseif !isnothing(decl)
            n_blocks = length(blocks)
            _adaptive_horseshoe_cells!(blocks, unsupported, ctx, logical,
                                       something(_sb_layout_labels(layout), ()),
                                       entry.block)
            length(blocks) == n_blocks &&
                _adaptive_population_prior_parameters!(unsupported, ctx, decl, logical)
        end
        for e in something(_sb_layout_cats(layout), ())
            decl = _adaptive_population_declaration(ctx, e.emitted)
            isnothing(decl) && continue
            decl.family in _ADAPTIVE_POPULATION_NORMAL || continue
            any(b -> e.address in b.population_columns,
                _brm_absorbing_blocks(d, logical)) && continue
            resolved = brm_population_effect_coordinates(d, logical, unc_names;
                                                         coefficient=e.address)
            (resolved.output.kind === :parameter &&
             isempty(resolved.output.constraints)) || continue
            n = length(resolved.coordinates)
            for (j, coordinate) in enumerate(resolved.coordinates)
                label = Symbol(e.address, "[", resolved.nonreference_levels[j], "]")
                _adaptive_population_cell!(blocks, unsupported, ctx, decl, j, n,
                    logical, label, resolved.output.name, coordinate, () -> nothing)
            end
        end
    end
    (; blocks, unsupported)
end

# A predictor prior that is neither a Normal BRM reads nor a Horseshoe, such as
# the one model SBBRMI emits when the coefficients' families differ (a bounded
# prior beside Normal ones), but that reads a sampled parameter (its keyword
# inputs): named in the warning, as the predictor (`coefficient = :*`).
function _adaptive_population_prior_parameters!(unsupported, ctx, decl, logical)
    read = [v for v in values(decl.keywords) if v isa Symbol && haskey(ctx.parameters, v)]
    isempty(read) && return nothing
    push!(unsupported, (; predictor=logical, coefficient=:*, reason=
        "its coefficients' prior reads the sampled " *
        join(("`$v`" for v in read), ", ") * " in a form that does not compile to " *
        "cells: a family other than Normal, or coefficients whose prior families " *
        "differ (a bounded prior beside Normal ones), which BRM emits as one model"))
    nothing
end

# One Normal-prior coefficient: its location must be a constant, its scale must
# compile and read at least one coordinate.
function _adaptive_population_cell!(blocks, unsupported, ctx, decl, j, n, logical,
                                    label, carrier, coordinate, column)
    refuse(reason) = (push!(unsupported, (; predictor=logical, coefficient=label,
                                          reason)); nothing)
    scale = _adaptive_population_entry(ctx, get(decl.keywords, :beta_scale, 1.0), j, n;
                                       column)
    scale isa _AdaptivePopulationSkip && return refuse(
        scale.reason === :zero_variance ?
            "its design column has zero variance, so its R2D2 scale is infinite" :
        scale.reason === :model_column ?
            "its design column is computed from parameters (a gathered latent field, " *
            "a covariate computed from parameters), so its R2D2 scale divides by that " *
            "column's variance per draw" :
            "its prior scale `$(get(decl.keywords, :beta_scale, 1.0))` is not one " *
            "expression per coefficient")
    program = try
        _adaptive_log_scale_program(scale, ctx, Symbol(logical, :., label))
    catch err
        err isa _AdaptiveScaleRefusal || rethrow()
        return refuse(_adaptive_scale_refusal_reason(err))
    end
    # A constant or data scale: a control would only rescale the draw.
    isempty(_adaptive_scale_coordinates(program)) && return nothing
    loc = _adaptive_population_entry(ctx, get(decl.keywords, :beta_loc, 0.0), j, n)
    loc = loc isa Symbol && haskey(ctx.data, loc) ? ctx.data[loc] :
          _adaptive_stan_expr_value(loc)
    loc isa Real && isfinite(loc) || return refuse(
        "its prior location `$loc` is not a constant")
    push!(blocks, _adaptive_population_block(logical, label, carrier, coordinate,
                                             1.0, loc, program))
    nothing
end

struct _AdaptivePopulationSkip
    reason::Symbol
end

# Coefficient `j` of `n`'s entry of a `beta_loc`/`beta_scale` argument: the
# argument itself when it is one scalar for every coefficient, entry `j` of a
# literal or data vector, or of a top-level assignment to one, and the R2D2
# scale of column `j` for `brm_r2d2_scale(...)`. A scalar expression is returned
# as written, for the compiler to resolve.
function _adaptive_population_entry(ctx, value, j, n; column=() -> nothing)
    v = _adaptive_stan_expr_value(value)
    v isa Real && return v
    if v isa Expr && v.head === :vect
        length(v.args) == n || return _AdaptivePopulationSkip(:shape)
        return v.args[j]
    end
    if v isa Expr && v.head === :call && _adaptive_is_r2d2_scale(v.args[1])
        return _adaptive_r2d2_scale_entry(ctx, v, j, n, column)
    end
    v isa Symbol || return v
    v in ctx.ambiguous && return _AdaptivePopulationSkip(:shape)
    if haskey(ctx.data, v)
        data = ctx.data[v]
        data isa Real && return data
        data isa AbstractVector{<:Real} && length(data) == n && return data[j]
        return _AdaptivePopulationSkip(:shape)
    end
    rhs = get(ctx.assignments, v, nothing)
    if rhs isa Expr && (rhs.head === :vect ||
                        (rhs.head === :call && _adaptive_is_r2d2_scale(rhs.args[1])))
        return _adaptive_population_entry(ctx, rhs, j, n; column)
    end
    v
end

_adaptive_is_r2d2_scale(f) = f === :brm_r2d2_scale ||
    (f isa Expr && f.head === :. && f.args[end] == QuoteNode(:brm_r2d2_scale)) ||
    (f isa GlobalRef && f.name === :brm_r2d2_scale)

# Column `j`'s scale under `brm_r2d2_scale(share_idx, fallback, varx, phi, R2,
# tau, n, k)` (the StanBlocks extension's `@deffun`): the fallback entry for a
# column outside the decomposition (`share_idx[j] == 0`), else
# `sqrt(phi[share_idx[j]] * R2 * tau^2 / varx[j])`, with `varx[j]` the column's
# sample variance computed from the data as the emitted transformed data does.
function _adaptive_r2d2_scale_entry(ctx, call, j, n, column)
    length(call.args) == 9 || return _AdaptivePopulationSkip(:shape)
    share, fallback, varx, phi, R2, tau = call.args[2:7]
    k = _adaptive_population_entry(ctx, share, j, n)
    k isa Integer || return _AdaptivePopulationSkip(:shape)
    k == 0 && return _adaptive_population_entry(ctx, fallback, j, n; column)
    v = _adaptive_r2d2_variance(ctx, varx, j, n, column)
    v isa _AdaptivePopulationSkip && return v
    isnothing(v) && return _AdaptivePopulationSkip(:shape)
    v > 0 && isfinite(v) || return _AdaptivePopulationSkip(:zero_variance)
    :(sqrt($phi[$k] * $R2 * $tau ^ 2 / $v))
end

# `varx[j]`: a data vector's entry, or the variance the emitted
# `brm_col_variances(X, m, n)` (design column `j`, whose values `column()`
# returns from the shared population design: the emitted `X` is a
# transformed-data expression, not plan data) or `brm_cat_variances(idx,
# n_levels, N)` (dummy column `j + 1` of the level codes `idx`) assigns. Stan's
# `variance` is the sample variance, as `Statistics.var` is. A column with no
# data values (a gathered latent field, a covariate computed from parameters)
# has its variance computed per draw by `brm_col_variances`, which no constant
# replaces: `_AdaptivePopulationSkip(:model_column)`.
function _adaptive_r2d2_variance(ctx, varx, j, n, column)
    varx isa Symbol || return nothing
    if haskey(ctx.data, varx)
        data = ctx.data[varx]
        return data isa AbstractVector{<:Real} && length(data) == n ? Float64(data[j]) :
            nothing
    end
    rhs = get(ctx.assignments, varx, nothing)
    rhs isa Expr && rhs.head === :call && !isempty(rhs.args) || return nothing
    f = rhs.args[1]
    f = f isa Expr && f.head === :. ? f.args[end].value : f
    if f === :brm_col_variances
        values = column()
        isnothing(values) && return _AdaptivePopulationSkip(:model_column)
        values isa AbstractVector{<:Real} && length(values) > 1 || return nothing
        return Float64(Statistics.var(values))
    elseif f === :brm_cat_variances
        codes = length(rhs.args) >= 2 ? get(ctx.data, rhs.args[2], nothing) : nothing
        codes isa AbstractVector{<:Integer} && length(codes) > 1 || return nothing
        N = length(codes)
        m = count(==(j + 1), codes)
        return m * (N - m) / (N * (N - 1))
    end
    nothing
end

# The sampled coefficient carrier of population block `block` (`<block>_beta_pop`,
# one labelled entry per design column), or `nothing`.
function _adaptive_population_carrier(d, block)
    found = [o for o in d.outputs
             if o.role === :population_effect && o.kind === :parameter &&
                !isnothing(o.declaration) && o.declaration.target === block &&
                o.name !== block && !isnothing(o.labels)]
    length(found) == 1 ? only(found) : nothing
end

# Predictor `logical`'s shared population design columns by label (the
# columns `_adaptive_numeric_columns` reads), built once per call. A term with
# no data columns (a gathered latent field, a covariate computed from
# parameters) contributes none, as there, and leaves the others' columns.
# `context` keeps the bound formula's context for the next predictor.
function _adaptive_design_columns(d::BRMDescriptor, context, logical)
    out = Dict{Symbol,Vector{Float64}}()
    isnothing(context[]) && (context[] = _brm_backend_context(_adaptive_formula(d)))
    op = linear_predictor_op(context[].parent, logical)
    isnothing(op) && return out
    _, rhs = getargs(op, 2)
    terms = Tuple(t for t in _brm_additive_terms(rhs) if
                  !_brm_prepares_term(t) && !(t isa ExprColumn{typeof(offset)}))
    data_columns(term; cellmeans) = something(_brm_design_columns(term; cellmeans), ())
    design = _brm_population_design(logical, terms, context[].data,
                                    get(context[].target_obs, logical, nothing);
                                    population_columns=data_columns)
    isnothing(design) && return out
    for c in design.columns
        c.values isa AbstractVector{<:Real} && (out[c.label] = Float64.(c.values))
    end
    out
end

# Horseshoe columns of population block `block`: SLIC scopes column `j`'s
# submodel call as `<block>_hs_<j>_<label>`, whose `raw` and `lambda` are sampled
# (LOCKSTEP: `_sb_horseshoe_popefs_model` in the StanBlocks extension). The cell
# is `raw`, compiled non-centred; its scale is `lambda` times the global scale.
function _adaptive_horseshoe_cells!(blocks, unsupported, ctx, logical, labels, block)
    for (j, label) in enumerate(labels)
        prefix = string(block, "_hs_", j, "_")
        stems = [String(o.name)[1:end - 4] for o in values(ctx.parameters)
                 if startswith(String(o.name), prefix) &&
                    endswith(String(o.name), "_raw")]
        length(stems) == 1 || continue
        stem = only(stems)
        raw = get(ctx.pos, stem * "_raw", 0)
        raw == 0 && continue
        lambda, tau = Symbol(stem, "_lambda"), _adaptive_horseshoe_tau(ctx, block, stem)
        haskey(ctx.parameters, lambda) && !isnothing(tau) || continue
        program = try
            _adaptive_log_scale_program(:($lambda * $tau), ctx, Symbol(logical, :., label))
        catch err
            err isa _AdaptiveScaleRefusal || rethrow()
            push!(unsupported, (; predictor=logical, coefficient=label,
                                reason=_adaptive_scale_refusal_reason(err)))
            continue
        end
        push!(blocks, _adaptive_population_block(logical, label, Symbol(stem, "_raw"),
                                                 raw, 0.0, 0.0, program))
    end
    blocks
end

# The global scale of the Horseshoe column `stem`: its own `tau`, or the
# predictor's shared one, times the column's ratio to it when the block's call
# of the column states one. `nothing` when the block samples neither.
function _adaptive_horseshoe_tau(ctx, block, stem)
    own = Symbol(stem, "_tau")
    haskey(ctx.parameters, own) && return own
    shared = Symbol(block, "_", _SB_HORSESHOE_TAU)
    haskey(ctx.parameters, shared) || return nothing
    column = Symbol(chop(stem; head=ncodeunits(String(block)) + 1, tail=0))
    written = _adaptive_submodel_keyword(ctx.plan.model.model, block, column, :tau)
    _rk_substitute(written, Dict{Symbol,Any}(_SB_HORSESHOE_TAU => shared))
end

# Keyword `key` of the submodel call `inner ~ f(; key = …)` inside the submodel
# that the model statement `outer ~ …` calls.
function _adaptive_submodel_keyword(body, outer::Symbol, inner::Symbol, key::Symbol)
    call(statements, target) = only(st.args[3] for st in statements.args
        if Meta.isexpr(st, :call, 3) && st.args[1] === :~ && st.args[2] === target)
    within = first(call(body, outer).args).model
    parameters = only(arg for arg in call(within, inner).args
        if Meta.isexpr(arg, :parameters))
    only(kw.args[2] for kw in parameters.args if kw.args[1] === key)
end

# The population cells a wrapper maps (`population = true`): every cell
# `cells.blocks` lists (`_adaptive_population_cells` on SBBRMI,
# `_rk_adaptive_population_cells` on RKBRMI) except a coefficient another
# family reads as an input: a car field's intercept (its cells are centred on
# it, from the source frame), a coordinate a level-mapped HSGP reads, and every
# coefficient of a predictor with a cdar walk in `:level` coordinates (the
# walk's fixed level frame projects them). Such a coefficient keeps its emitted
# frame. The coefficients whose prior does not compile (`cells.unsupported`)
# keep theirs too; with `warn`, one warning names them.
function _adaptive_population_wrapper_blocks(cells, car_blocks, level_blocks,
                                             cdar_logicals; warn=false)
    warn && !isempty(cells.unsupported) && @warn(
        "BRM adaptive centering: these population coefficients keep their emitted " *
        "frame, because their prior does not compile to an online location and " *
        "log-scale:\n" * join(("  $(u.predictor).$(u.coefficient): $(u.reason)"
                               for u in cells.unsupported), "\n"))
    read = Set{Int}()
    for block in car_blocks
        block.intercept == 0 || push!(read, block.intercept)
    end
    for block in level_blocks
        union!(read, _adaptive_read_coordinates(block))
    end
    R2D2AdaptiveCenteringBlock[b for b in cells.blocks
        if !(b.effects[1, 1] in read) && !(b.ranef.binding in cdar_logicals)]
end
