# ---- Grouping means as coordinates of their own ------------------------------
#
# With two or more groupings on one coefficient (`mu ~ 1 + (1 | a) + (1 | b)`),
# the likelihood reads `beta + b_a[i] + b_b[j]`: a constant moves freely between
# `beta` and the mean of either grouping's effects, and only the priors hold it.
# No control of a cell removes that direction, because every cell of `a` is
# centred on the same `beta` (snag mm-shares-interc-1d8e21cb, decision 1615d0t).
#
# The fixed map here removes it by a change of coordinates, before any centring.
# For a block with standardized effects `z[l, g]` and `b[k, g] = sum_l C[k, l] *
# z[l, g]`, over the levels `R` its data rows read (`n = |R|`):
#
# - every row `z[l, R]` is reflected, `u = H z`, by the Householder reflection
#   that maps the constant vector to one coordinate, the head level `h`:
#   `u[h] = sum(z) / sqrt(n)`, `u[i] = z[i] - kappa(z)` for `i != h`, with
#   `kappa(z) = sum_g q[g] * z[g]`, `q[h] = -1 / sqrt(n)` and
#   `q[g] = 1 / (sqrt(n) * (sqrt(n) - 1))` otherwise. `H` is orthogonal and its
#   own inverse, so `u` has the prior of `z`: independent standard normals;
# - a matched population coefficient absorbs the block's mean,
#   `beta' = beta + sum_g p[g] * b[k, g]`, with weights `p` that sum to one.
#   Beside the sum-to-zero contrasts of another grouping, `beta` is the sampled
#   sum of the coefficient and that grouping's mean.
#
# Both steps have log-Jacobian 0 and the model, its priors and its returned
# draws do not change. The `n - 1` contrasts carry no constant, so their cells
# are centred without the coefficient; the mean cell is informed by the prior
# alone (up to `p`) and is centred on 0.
#
# The weights are the coefficient's own row weights, `p[g] = sum_i x[i]^2 *
# w[i, g] / sum_i x[i]^2` (`n_g / n` for an intercept; `w` is a row's share of
# level `g`). They make `beta'` orthogonal to the contrasts under a Gaussian
# likelihood, and a level few rows read moves `beta'` little. They are read from
# the design, never from the fit. Any weights that sum to one keep the map exact,
# so a design that cannot be read falls back to the plain mean over all levels.
#
# A grouping that contains another one (`a` in `(1 | a) + (1 | a:b)`) uses the
# reflection's own weights `q` instead, which also sum to one. The finer
# grouping's cells are centred on the level's total, `beta + b[g]`, and with
# `beta' = beta + sum_g q[g] * b[g]` that total is `beta' + e[g]`, `e[g]` being
# the effect of the reflected cell `g`: each cell still reads one containing
# cell. Only the head level has no cell of its own; its total is
# `beta' + sum(e[i] for i != h) / (sqrt(n) - 1)` (`_AdaptiveRanefLocations.sums`).
# The contrasts keep the location their level had, because `beta' + e[g]` is
# what the level's rows see. The head's total ties `beta'` to every contrast, so
# the head is the level with the least weight, not the most.

"""
    _AdaptiveMeanShift(term, coefficient, weights)

Term `term` of a split block moves its weighted mean (`weights`, aligned with
the block's `levels`, summing to one) into population coordinate `coefficient`.
"""
struct _AdaptiveMeanShift
    term::Int
    coefficient::Int
    weights::Vector{Float64}
end

"""
    _AdaptiveBlockMeans(block, levels, effects, shifts)

One split block: the levels its rows read with the head level first, their
coordinates (`effects[l, i]`, term `l` of `levels[i]`), and the coefficients
that absorb its means.
"""
struct _AdaptiveBlockMeans
    block::AbstractAdaptiveCenteringBlock
    levels::Vector{Int}
    effects::Matrix{Int}
    shifts::Vector{_AdaptiveMeanShift}
end

# What must keep its own coordinate: population coordinates another cell
# rewrites or a scale reads, and the predictors of `cdar` level walks, whose own
# fixed frame already reflects every block with an intercept on them
# (`_CDARFixedFrame.commons`).
struct _AdaptiveHeldCoefficients
    coordinates::Set{Int}
    predictors::Set{Symbol}
end
_AdaptiveHeldCoefficients() = _AdaptiveHeldCoefficients(Set{Int}(), Set{Symbol}())

# Non-centring a population cell (`:pop`) needs the coefficient itself, and a
# scale must read the model's value, so both hold their coordinates.
function _adaptive_held_coefficients(blocks, population_blocks, level_blocks, predictors)
    held = Set{Int}()
    for b in population_blocks
        union!(held, vec(b.effects), _adaptive_read_coordinates(b))
    end
    for b in blocks
        b isa R2D2AdaptiveCenteringBlock && union!(held, _adaptive_read_coordinates(b))
    end
    for b in level_blocks
        union!(held, _adaptive_read_coordinates(b))
    end
    _AdaptiveHeldCoefficients(held, Set{Symbol}(predictors))
end

# The coordinate that can absorb the mean of a grouping's effects on coefficient
# `label`: the coefficient's own (`coordinate`), or, where the sum-to-zero
# contrasts of another grouping absorbed the coefficient, the sampled sum of it
# and that grouping's mean. The rows read that sum as they would the coefficient.
function _adaptive_absorbing_coordinate(descriptor, predictor, label, coordinate, unc_names)
    coordinate == 0 || return coordinate
    for b in _brm_absorbing_blocks(descriptor, predictor)
        b isa S2ZEffectBlock || continue
        p = findfirst(==(label), b.population_columns)
        isnothing(p) && continue
        return something(findfirst(==("$(b.population).$p"), unc_names), 0)
    end
    0
end

_adaptive_level_scaled(::AdaptiveCenteringBlock) = false
_adaptive_level_scaled(b::R2D2AdaptiveCenteringBlock) = !isempty(b.mixing)

# The rows of one random-effect term: its design column, and each row's levels
# (as positions in `ranef.levels`) with their weights, membership fastest.
struct _AdaptiveTermRows
    values::Vector{Float64}
    levels::Vector{Int}
    weights::Vector{Float64}
    n_memberships::Int
end

# The coefficient name a block's margins give a column of the shared design. Both
# backends name a factor's columns after its block (`h__ref_3` for `factor(h;
# ref=3)`, which the shared label leaves out) and the level: SBBRMI by its number,
# RKBRMI by its value (`_rk_adaptive_column_name`).
_adaptive_column_name(column) = _brm_population_column_is_categorical(column) ?
    Symbol(column.effect_block, :_dummy_, column.preprocess.const_.level) : column.label

# Rows of term `coefficient` of `predictor` in block `ranef`, from BRM's shared
# geometry. `column_name` gives the coefficient name the backend's margins have
# for a design column. `nothing` when it cannot be read, `:unnormalized` for a
# multi-membership term with `normalize = false`: its rows' weights do not sum
# to one, so a constant in its effects is no constant in the predictor.
function _adaptive_term_rows(p::_AdaptiveProjector, predictor::Symbol,
                             coefficient::Symbol, ranef::RanefBlock, column_name)
    context = _adaptive_projector_context(p)
    lookup = Dict{Any,Int}(_brm_transport_level(l) => g for (g, l) in enumerate(ranef.levels))
    for i in _adaptive_term_declarations(context.group_declarations, predictor, ranef)
        declaration = context.group_declarations[i]
        membership = declaration.raw_group isa MultiMembershipTerm
        # Both contexts list the model's declarations in the same order.
        source = membership ? _adaptive_member_context(p) : context
        chosen = source.group_declarations[i]
        plans = _brm_simple_random_effect_plans(p.brmi, predictor, source;
                                                select = x -> x === chosen)
        for plan in something(plans, ())
            isnothing(plan.by) || continue
            membership || plan.group === ranef.group || continue
            column = findfirst(c -> column_name(c) === coefficient, collect(plan.columns))
            isnothing(column) && continue
            membership && !plan.normalize && return :unnormalized
            M = membership ? plan.n_memberships : 1
            values = Float64.(plan.columns[column].values)
            length(plan.indices) == M * length(values) || return nothing
            levels = Int[get(lookup, _brm_transport_level(plan.levels[i]), 0)
                         for i in plan.indices]
            any(iszero, levels) && return nothing
            weights = membership ? collect(Float64, plan.weights) : ones(length(levels))
            length(weights) == length(levels) || return nothing
            return _AdaptiveTermRows(values, levels, weights, M)
        end
    end
    nothing
end

# The declarations that can hold a term of block `ranef` on `predictor`. Two
# `mm(...)` blocks over the same columns differ in their weights or in
# `normalize`, which a block keeps in its name alone.
function _adaptive_term_declarations(declarations, predictor, ranef)
    member(d) = d.raw_group isa MultiMembershipTerm
    at = findall(collect(declarations)) do d
        d.predictor === predictor && d.id === ranef.id && !(d.descriptor isa Tuple) &&
            (!member(d) || _brm_mm_group_names(d.raw_group) == ranef.group)
    end
    suffix(i) = _brm_mm_suffix(declarations[i].raw_group)
    allequal(suffix(i) for i in at if member(declarations[i])) && return at
    filter(i -> !member(declarations[i]) ||
                endswith(String(ranef.binding), String(suffix(i))), at)
end

# The sampled coefficient with the term's own design column, 0 for none. A factor's
# levels have other names as coefficients than as random slopes and may be coded
# from another reference, so the columns themselves are compared: with the levels
# of every factor that is a coefficient block, and with the population design,
# which holds a plain string column's indicators on SBBRMI.
_adaptive_column_coefficient(projector, predictor, ::Nothing) = 0
function _adaptive_column_coefficient(p::_AdaptiveProjector, predictor,
                                      rows::_AdaptiveTermRows)
    at = findfirst(!iszero, rows.values)
    isnothing(at) && return 0
    for cat in p.categorical(predictor)
        length(cat.codes) == length(rows.values) || continue
        code = cat.codes[at]
        all(((c, v),) -> v == (c == code), zip(cat.codes, rows.values)) &&
            return get(cat.coordinates, code, 0)
    end
    for column in _adaptive_numeric_columns(p.brmi, _adaptive_projector_context(p),
            predictor, length(rows.values), label -> p.coordinate(predictor, label);
            row_source=rows.values)
        column.values == rows.values && return column.coordinate
    end
    0
end

# `p[g]` over all `G` levels, or `nothing` without rows that inform the term.
_adaptive_mean_weights(::Nothing, G) = nothing
function _adaptive_mean_weights(rows::_AdaptiveTermRows, G)
    w = zeros(G)
    for i in eachindex(rows.values), m in 1:rows.n_memberships
        q = (i - 1) * rows.n_memberships + m
        w[rows.levels[q]] += abs2(rows.values[i]) * rows.weights[q]
    end
    total = sum(w)
    isfinite(total) && total > 0 && all(>=(0), w) ? w ./ total : nothing
end

# The split of one block, or `nothing` when it keeps its coordinates. It does
# when no term has a coefficient that can absorb its mean, and
# - inside a stratified grouping (`gr(g, by = b)`) or a Student-t block: levels
#   have scales of their own, so no fixed rotation of the standardized effects
#   holds their common mean;
# - when its levels are centred on the effects of a coarser grouping holding
#   them (`containers`), one level each, not on one shared coefficient. A
#   grouping nested in one that does not carry the term, or that cannot be read
#   as a container, has no such centre and is split like any other;
# - when the fixed frame of a `cdar` level walk already reflects it.
# `containing` says that another block's cells are centred on this block's.
function _adaptive_block_means(block, locations, margins, projector,
                               coefficient_of, held, column_name, containing=false)
    ranef = block.ranef
    K, G = ranef.n_terms, ranef.n_groups
    isnothing(ranef.by) && !_adaptive_level_scaled(block) || return nothing
    isnothing(locations.containers) || all(isempty, locations.containers) || return nothing
    labels = get(margins, ranef.binding, ())
    length(labels) == K || return nothing
    any(l -> l.coefficient === :Intercept && l.predictor in held.predictors, labels) &&
        return nothing
    shifts = Tuple{Int,Int,Vector{Float64}}[]
    for k in 1:K
        (; predictor, coefficient) = labels[k]
        j = coefficient_of(predictor, coefficient)
        j == 0 && coefficient === :Intercept && continue
        rows = _adaptive_term_rows(projector, predictor, coefficient, ranef, column_name)
        rows === :unnormalized && continue
        j == 0 && (j = _adaptive_column_coefficient(projector, predictor, rows))
        (j == 0 || j in held.coordinates) && continue
        push!(shifts, (k, j, something(_adaptive_mean_weights(rows, G), fill(1 / G, G))))
    end
    isempty(shifts) && return nothing
    weight = sum(last, shifts)
    read = findall(>(0), weight)
    head = containing ? read[argmin(weight[read])] : argmax(weight)
    levels = vcat(head, filter(!=(head), read))
    if containing                       # a scalar block: one term, one shift
        k, j, _ = only(shifts)
        q = length(levels) == 1 ? [1.0] : _adaptive_mean_direction(length(levels))
        return _AdaptiveBlockMeans(block, levels, block.effects[:, levels],
                                   [_AdaptiveMeanShift(k, j, q)])
    end
    _AdaptiveBlockMeans(block, levels, block.effects[:, levels],
        [_AdaptiveMeanShift(k, j, w[levels]) for (k, j, w) in shifts])
end

# Split every block of one scope that can be, recording each in `means` and
# replacing its entry of `out` by the locations of its reflected cells, and the
# entries of the cells that read them.
function _adaptive_split_means!(means, out, blocks, margins, projector,
                                coefficient_of, held, column_name=_adaptive_column_name)
    containing = Base.IdSet{Any}()
    for block in blocks
        cells = out[block].containers
        isnothing(cells) && continue
        for cell in cells, (container, _, _) in cell
            push!(containing, container)
        end
    end
    for block in blocks
        split = _adaptive_block_means(block, out[block], margins, projector,
                                      coefficient_of, held, column_name,
                                      block in containing)
        isnothing(split) && continue
        push!(means, split)
        if block in containing
            foreach(inner -> _adaptive_read_split!(out[inner], split), blocks)
            out[block] = _adaptive_containing_locations(out[block], split)
        else
            out[block] = _adaptive_split_locations(out[block], split)
        end
    end
    means
end

# The locations of a split containing block: its contrasts keep theirs. The mean
# cell and the levels no row reads are centred on 0, so the coefficient becomes
# an entry of each contrast instead of the term's.
function _adaptive_containing_locations(locations, split)
    G = split.block.ranef.n_groups
    factors, weights = [Int[] for _ in 1:1, _ in 1:G], [Float64[] for _ in 1:1, _ in 1:G]
    scales = [Int[] for _ in 1:1, _ in 1:G]
    walks = [Tuple{Any,Int,Float64}[] for _ in 1:1, _ in 1:G]
    j = locations.coefficient[1]
    for g in split.levels[2:end]
        j == 0 || (push!(factors[1, g], j); push!(weights[1, g], 1.0); push!(scales[1, g], 0))
        isnothing(locations.factors) && continue
        append!(factors[1, g], locations.factors[1, g])
        append!(weights[1, g], locations.factor_weights[1, g])
        append!(scales[1, g], locations.factor_scales[1, g])
        append!(walks[1, g], locations.walks[1, g])
    end
    _AdaptiveRanefLocations([0], factors, [Tuple{Any,Int,Int}[] for _ in 1:1, _ in 1:G],
                            weights, scales, walks)
end

# Cells inside the head level of a split containing block read the weighted sum
# of its contrasts instead of the head's cell, which is now the mean.
function _adaptive_read_split!(locations, split)
    isnothing(locations.containers) && return
    head, n = first(split.levels), length(split.levels)
    for i in eachindex(locations.containers)
        entries = locations.containers[i]
        at = findfirst(e -> first(e) === split.block && last(e) == head, entries)
        isnothing(at) && continue
        deleteat!(entries, at)
        for g in split.levels[2:end]
            push!(locations.sums[i], (split.block, g, 1 / (sqrt(n) - 1)))
        end
    end
end

# The reflection's coefficients `q` over `n` levels, head first.
function _adaptive_mean_direction(n)
    n == 1 && return [0.0]
    r = sqrt(n)
    vcat(-1 / r, fill(1 / (r * (r - 1)), n - 1))
end

# `H` applied to per-level location entries (`entries[i][key] = weight`, head
# first): the entries of every reflected cell. Entries equal in every level
# cancel in the contrasts, which is how the coefficient leaves them.
function _adaptive_reflect_entries(entries::Vector{Dict{T,Float64}}) where {T}
    n = length(entries)
    n == 1 && return entries
    q = _adaptive_mean_direction(n)
    common, head, size = Dict{T,Float64}(), Dict{T,Float64}(), Dict{T,Float64}()
    for (i, cell) in enumerate(entries), (key, w) in cell
        common[key] = get(common, key, 0.0) + q[i] * w
        head[key] = get(head, key, 0.0) + w / sqrt(n)
        size[key] = max(get(size, key, 0.0), abs(w))
    end
    keep(cell) = filter(((key, w),) -> abs(w) > 1e-12 * size[key], cell)
    out = [keep(mergewith(+, cell, Dict(key => -w for (key, w) in common)))
           for cell in entries]
    out[1] = keep(head)
    out
end

# The locations of a split block's cells. A shifted term's contrasts read the
# reflected projections without the coefficient, and its mean cell and the
# levels no row reads are centred on 0. A term that is not shifted keeps its
# whole location, reflected with its effects. Every entry is a weighted
# read-only coordinate, so the per-term coefficient is one too.
function _adaptive_split_locations(locations, split::_AdaptiveBlockMeans)
    K, G = split.block.ranef.n_terms, split.block.ranef.n_groups
    shifted = Set(s.term for s in split.shifts)
    factors = [Int[] for _ in 1:K, _ in 1:G]
    weights = [Float64[] for _ in 1:K, _ in 1:G]
    scales = [Int[] for _ in 1:K, _ in 1:G]
    walks = [Tuple{Any,Int,Float64}[] for _ in 1:K, _ in 1:G]
    for k in 1:K
        read = [Dict{Tuple{Int,Int},Float64}() for _ in 1:G]
        steps = [Dict{Tuple{Int,Int},Float64}() for _ in 1:G]
        walk_blocks = Any[]
        for g in 1:G
            j = locations.coefficient[k]
            j == 0 || k in shifted || (read[g][(j, 0)] = 1.0)
            isnothing(locations.factors) && continue
            for (i, w, s) in zip(locations.factors[k, g], locations.factor_weights[k, g],
                                 locations.factor_scales[k, g])
                read[g][(i, s)] = get(read[g], (i, s), 0.0) + w
            end
            for (block, step, w) in locations.walks[k, g]
                b = findfirst(o -> o === block, walk_blocks)
                isnothing(b) && (push!(walk_blocks, block); b = length(walk_blocks))
                steps[g][(b, step)] = get(steps[g], (b, step), 0.0) + w
            end
        end
        for cells in (read, steps)
            cells[split.levels] = _adaptive_reflect_entries(cells[split.levels])
            k in shifted || continue
            empty!(cells[first(split.levels)])
            foreach(g -> empty!(cells[g]), setdiff(1:G, split.levels))
        end
        for g in 1:G
            for (j, s) in sort!(collect(keys(read[g])))
                push!(factors[k, g], j)
                push!(weights[k, g], read[g][(j, s)])
                push!(scales[k, g], s)
            end
            # Walk by walk, step by step: the accessor computes a walk's scale
            # once per run of its entries.
            for (b, step) in sort!(collect(keys(steps[g])))
                push!(walks[k, g], (walk_blocks[b], step, steps[g][(b, step)]))
            end
        end
    end
    coefficient = zeros(Int, K)
    all(isempty, factors) && all(isempty, walks) &&
        return _AdaptiveRanefLocations(coefficient, nothing, nothing)
    _AdaptiveRanefLocations(coefficient, factors,
        [Tuple{Any,Int,Int}[] for _ in 1:K, _ in 1:G], weights, scales, walks)
end

# ---- The fixed map and its pullback ------------------------------------------

# `H` in place on the coordinates `index` of `x`, head first.
function _adaptive_reflect!(x, index)
    n = length(index)
    n == 1 && return x
    total = zero(eltype(x))
    for i in index
        total += x[i]
    end
    r = sqrt(n)
    head = total / r
    kappa = (head - x[index[1]]) / (r - 1)
    x[index[1]] = head
    for i in 2:n
        x[index[i]] -= kappa
    end
    x
end

_adaptive_term_log_scale(x, b::AdaptiveCenteringBlock, k) = x[b.log_scales[k]]
_adaptive_term_log_scale(x, b::R2D2AdaptiveCenteringBlock, k) =
    _adaptive_log_scale(x, b.table, k)

_adaptive_known_cpc(::AdaptiveCenteringBlock) = false
_adaptive_known_cpc(b::R2D2AdaptiveCenteringBlock) = !isempty(b.cholesky_cpc)
_adaptive_term_cpc(x, b, q) = _adaptive_known_cpc(b) ? convert(eltype(x), b.cholesky_cpc[q]) :
    tanh(x[b.cholesky_free[q]])

# Row `k` of the correlation factor `L`, the stick walk of Stan's
# `cholesky_factor_corr`.
function _adaptive_factor_row(x, block, k)
    row = Vector{eltype(x)}(undef, k)
    stick = one(eltype(x))
    offset = (k - 1) * (k - 2) ÷ 2
    for l in 1:k-1
        z = _adaptive_term_cpc(x, block, offset + l)
        row[l] = stick * z
        stick *= sqrt(1 - z * z)
    end
    row[k] = stick
    row
end

# The weighted mean of row `l` of the block's model coordinates.
function _adaptive_weighted_mean(x, split, shift, l)
    acc = zero(eltype(x))
    for (i, w) in enumerate(shift.weights)
        acc += w * x[split.effects[l, i]]
    end
    acc
end

# `sum_g p[g] * b[k, g]` at model coordinates `x`: the effects themselves where
# the block is compiled centred, `C * z` where it is not.
function _adaptive_block_mean(x, split, shift)
    block, k = split.block, shift.term
    block.target_c == 1 && return _adaptive_weighted_mean(x, split, shift, k)
    row = _adaptive_factor_row(x, block, k)
    acc = zero(eltype(x))
    for l in 1:k
        acc += row[l] * _adaptive_weighted_mean(x, split, shift, l)
    end
    exp(_adaptive_term_log_scale(x, block, k)) * acc
end

function _adaptive_reflect_means!(x, means)
    for split in means, l in axes(split.effects, 1)
        _adaptive_reflect!(x, view(split.effects, l, :))
    end
    x
end

function _adaptive_shift_means!(x, means, sign)
    for split in means, shift in split.shifts
        x[shift.coefficient] += sign * _adaptive_block_mean(x, split, shift)
    end
    x
end

# Split coordinates to the model's, and back. The effects are the model's when
# a mean is read, in both directions, and no block mean reads a coefficient, so
# coefficients that several blocks share are shifted one block at a time.
_adaptive_means_to_model!(y, x, means) =
    (y === x || copyto!(y, x); _adaptive_shift_means!(_adaptive_reflect_means!(y, means), means, -1))
_adaptive_means_from_model!(x, y, means) =
    (x === y || copyto!(x, y); _adaptive_reflect_means!(_adaptive_shift_means!(x, means, 1), means))

# `g += seed * d log(tau[k]) / dx`, atom by atom as `_adaptive_log_scale` sums it.
function _adaptive_log_scale_pullback!(g, x, b::AdaptiveCenteringBlock, k, seed)
    g[b.log_scales[k]] += seed
    g
end
function _adaptive_log_scale_pullback!(g, x, b::R2D2AdaptiveCenteringBlock, k, seed)
    t = b.table
    for q in t.linear[k]:t.linear[k + 1] - 1
        g[t.linear_index[q]] += seed * t.linear_weight[q]
    end
    for q in t.unit[k]:t.unit[k + 1] - 1
        j = t.unit_index[q]
        s = _adaptive_inv_logit(x[j])
        g[j] += seed * (t.unit_log[q] * (1 - s) - t.unit_log1m[q] * s)
    end
    for q in t.simplex[k]:t.simplex[k + 1] - 1
        offset = t.simplex_coordinates[q] - 1
        n = t.simplex_coordinates[q + 1] - offset - 1
        _adaptive_log_simplex_pullback!(g, x, t.simplex_coordinate, offset, n,
                                        t.simplex_entry[q], seed * t.simplex_weight[q])
    end
    for q in t.bounded[k]:t.bounded[k + 1] - 1
        j, lower, upper = t.bounded_index[q], t.bounded_lower[q], t.bounded_upper[q]
        s = isfinite(upper) ? _adaptive_inv_logit(x[j]) : one(eltype(x))
        slope = iszero(lower) ? (isfinite(upper) ? 1 - s : s) :
            (isfinite(upper) ? (upper - lower) * s * (1 - s) : exp(x[j])) /
            _adaptive_constrain(x[j], lower, upper)
        g[j] += seed * t.bounded_weight[q] * slope
    end
    g
end

# `_adaptive_log_simplex`: `z[entry] - logsumexp(z)` of the isometric log-ratio
# vector, `z[j] = sum(w[i] * y[i] for i >= j) - (j - 1) * w[j - 1] * y[j - 1]`.
function _adaptive_log_simplex_pullback!(g, x, coordinate, offset, N, entry, seed)
    N == 0 && return g
    z = [_adaptive_simplex_ilr(x, coordinate, offset, N, j) for j in 1:N+1]
    share = exp.(z .- maximum(z))
    share ./= sum(share)
    dz = [(j == entry) - share[j] for j in 1:N+1]
    below = zero(eltype(dz))
    for i in 1:N
        below += dz[i]
        g[coordinate[offset + i]] += seed * (below - i * dz[i + 1]) / sqrt(i * (i + 1))
    end
    g
end

# `g += d(sum(seed[l] * L[k, l])) / dx` through row `k` of the correlation
# factor, the stick walk reversed. `d tanh = 1 - z^2` is folded in, so a
# correlation that rounds to one divides by nothing.
function _adaptive_factor_row_pullback!(g, x, block, k, seed)
    _adaptive_known_cpc(block) && return g
    offset = (k - 1) * (k - 2) ÷ 2
    row = _adaptive_factor_row(x, block, k)
    z = [_adaptive_term_cpc(x, block, offset + l) for l in 1:k-1]
    sticks = accumulate((s, v) -> s * sqrt(1 - v * v), z; init=one(eltype(x)))
    behind = seed[k]
    for l in k-1:-1:1
        root = sqrt(1 - z[l] * z[l])
        stick = l == 1 ? one(eltype(row)) : sticks[l - 1]
        g[block.cholesky_free[offset + l]] +=
            stick * (seed[l] * root * root - behind * z[l] * root)
        behind = behind * root + seed[l] * z[l]
    end
    g
end

# The pullback of `_adaptive_shift_means!(x, means, sign)` in place on `g`, with
# the effects of `y` at their model values. No block mean reads a coefficient, so
# the coefficients' own gradients pass through unchanged and each is the seed of
# every mean it absorbs.
function _adaptive_shift_pullback!(g, y, means, sign)
    for split in means, shift in split.shifts
        block, k = split.block, shift.term
        seed = sign * g[shift.coefficient]
        if block.target_c == 1
            for (i, w) in enumerate(shift.weights)
                g[split.effects[k, i]] += seed * w
            end
            continue
        end
        tau = exp(_adaptive_term_log_scale(y, block, k))
        row = _adaptive_factor_row(y, block, k)
        means_z = [_adaptive_weighted_mean(y, split, shift, l) for l in 1:k]
        for l in 1:k, (i, w) in enumerate(shift.weights)
            g[split.effects[l, i]] += seed * tau * row[l] * w
        end
        _adaptive_log_scale_pullback!(g, y, block, k, seed * tau * dot(row, means_z))
        _adaptive_factor_row_pullback!(g, y, block, k, (seed * tau) .* means_z)
    end
    g
end

"""
    _adaptive_means_pullback(y, means, g_y)
    _adaptive_means_inverse_pullback(y, means, g_x)

The gradient in the split coordinates of a function whose gradient at the model
point `y` is `g_y`, and the gradient at `y` of one whose gradient in the split
coordinates is `g_x`. The map has log-Jacobian 0, so each is the whole chain rule.
"""
_adaptive_means_pullback(y, means, g_y) = _adaptive_reflect_means!(
    _adaptive_shift_pullback!(_adaptive_gradient_copy(y, g_y), y, means, -1), means)
_adaptive_means_inverse_pullback(y, means, g_x) = _adaptive_shift_pullback!(
    _adaptive_reflect_means!(_adaptive_gradient_copy(y, g_x), means), y, means, 1)
_adaptive_gradient_copy(y, g) = Vector{promote_type(eltype(y), eltype(g))}(g)

# The serializable definition of the map, compared on resume and written into
# checkpoints: coordinates, weights and the scales it reads, no fitted rows.
_adaptive_means_definition(means) = [(;
    binding=s.block.ranef.binding, target=s.block.target_c, levels=copy(s.levels),
    effects=copy(s.effects), log_scales=_adaptive_cell_log_scales(s.block),
    cholesky_free=copy(s.block.cholesky_free), cpc=_adaptive_cell_cpc(s.block),
    shifts=[(; w.term, w.coefficient, weights=copy(w.weights)) for w in s.shifts])
    for s in means]

# What a split block's coordinates are, by coordinate: its mean or a contrast.
function _adaptive_split_kinds(means)
    kinds = Dict{Int,Symbol}()
    for split in means, i in axes(split.effects, 2), j in view(split.effects, :, i)
        kinds[j] = i == 1 ? :mean : :contrast
    end
    kinds
end

# The `level` a reader reports for coordinate `index` of level `level`.
function _adaptive_split_level(kinds, index, level)
    kind = get(kinds, index, nothing)
    isnothing(kind) ? level : kind === :mean ? :mean : (:contrast, level)
end
