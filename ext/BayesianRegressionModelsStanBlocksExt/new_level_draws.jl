# Predictive draws at new rows of a fit whose rows name both group levels the
# fit has seen and new ones. `reprocess` keeps the fitted effects of every level
# or, with `resample_groups`, of none, so the rows are split by the groupings
# whose level is new, and each part is replayed on its own.

"""
    brm_predictive_draws(fit::SBBRMI, draws, names, rows; seed, new_levels=())

Predict new `rows` from the draws of a fit: one draws × rows matrix per
response, column `i` for row `i`. `draws` is draws × coordinates in the order of
`names`, the fitted model's `param_unc_names`. The rows need no response column.

`new_levels` names the groupings whose rows may have levels the fit has not
seen, for example `new_levels=[:district]`. A new level's effects are drawn
from the fitted population of that grouping, once per posterior draw; a level
the fit has seen keeps its fitted effects. A new level of a grouping that is not
named is refused, as [`reprocess`](@ref) refuses it.

The rows are split by the groupings in which their level is new, and every part
is a replay with a Stan program of its own
(`reprocess(fit, part; resample_groups)`). Draw `i` of every part uses posterior
draw `i`, so rows of different parts share the fitted parameters. Three things
follow from the split:

- One new level in rows of two parts (a new district in a known and in a new
  year) gets separate effects there, each with the right distribution. Every row
  is right on its own, and a sum over these rows has too little spread. A
  warning names the grouping.
- The rows of one `@plate` cell must be in one part; otherwise the call is
  refused.
- A value the model computes over all rows of the data, such as `mean(x)`, is
  computed over the rows of the part. `constant(mean(x))` keeps the fit's.
"""
function brm_predictive_draws(fit::SBBRMI, draws::AbstractMatrix, names, rows;
                              seed::Integer, new_levels=())
    size(draws, 1) > 0 || error("BRM prediction requires at least one draw")
    groups = new_levels isa Symbol ? (new_levels,) : Tuple(new_levels)
    parts = _sb_new_level_parts(fit, rows, groups)
    results = map(enumerate(parts)) do (k, part)
        replay = reprocess(fit, part.data; resample_groups=part.groups)
        problem = StanBlocks.stan_instantiate(replay)
        # Draw `i` of part `k` has a random stream of its own.
        part_seed = Base.checked_add(seed, Base.checked_mul(k - 1, size(draws, 1)))
        moved = transport_draws(fit, replay, draws, names,
            BridgeStan.param_unc_names(problem.model); rng=Random.Xoshiro(part_seed))
        brm_predictive_draws(brm_descriptor(replay), moved; problem, seed=part_seed,
                             data=part.data)
    end
    length(parts) == 1 && return only(results)
    n = sum(part -> length(part.rows), parts)
    map(NamedTuple{keys(first(results))}(keys(first(results)))) do response
        out = Matrix{Float64}(undef, size(draws, 1), n)
        for (part, result) in zip(parts, results)
            out[:, part.rows] = result[response]
        end
        out
    end
end

# The rows by the groupings whose level is new there: `(; groups, rows, data)`
# per part, `rows` being positions in the given table.
function _sb_new_level_parts(fit, rows, groups)
    isempty(groups) && return [(; groups=Symbol[], rows=Int[], data=rows)]
    is_new = map(groups) do g
        levels = _sb_fitted_group_levels(fit, g)
        [!(value in levels) for value in _brm_group_values(_brm_df_column(rows, g))]
    end
    n = length(first(is_new))
    all(flags -> length(flags) == n, is_new) || error(
        "BRM prediction: the columns $(join(groups, ", ")) of `new_levels` have " *
        "$(join(map(length, is_new), ", ")) values; they must be columns of the same rows")
    keys_of_rows = [Symbol[g for (g, flags) in zip(groups, is_new) if flags[i]] for i in 1:n]
    parts = [findall(==(key), keys_of_rows) for key in unique(keys_of_rows)]
    if length(parts) > 1
        _sb_check_plate_parts(fit, rows, parts)
        _sb_warn_shared_new_levels(rows, groups, is_new, parts)
    end
    [(; groups=keys_of_rows[first(part)], rows=part,
        data=length(parts) == 1 ? rows : _sb_take_rows(rows, part, n)) for part in parts]
end

function _sb_fitted_group_levels(fit, group)
    levels = [entry.const_.levels for entry in values(fit.preproc)
              if entry.kind === :group_index && entry.raw_ref === group]
    isempty(levels) && error(
        "BRM prediction: `new_levels` names `$group`, which is no grouping column of " *
        "this model with fitted levels. It has " *
        "$(Tuple(sort!(unique(Symbol[e.raw_ref for e in values(fit.preproc)
                                     if e.kind === :group_index && e.raw_ref isa Symbol]))))")
    Set(reduce(intersect, levels))
end

# A plate's cell is computed from all its rows.
function _sb_check_plate_parts(fit, rows, parts)
    for column in unique(entry.raw_ref[2] for entry in values(fit.preproc)
                         if entry.kind === :kernel_ragged)
        values = _brm_group_values(_brm_df_column(rows, column))
        cells = [Set(values[part]) for part in parts]
        for i in eachindex(cells), j in 1:i-1
            shared = intersect(cells[i], cells[j])
            isempty(shared) || error(
                "BRM prediction: the rows of `$column` = $(repr(first(shared))) are one plate " *
                "cell, but some of them have a new level where others have a fitted one. " *
                "Predict such a cell with rows that are new in the same groupings")
        end
    end
end

function _sb_warn_shared_new_levels(rows, groups, is_new, parts)
    for (group, flags) in zip(groups, is_new)
        values = _brm_group_values(_brm_df_column(rows, group))
        named = [Set(values[i] for i in part if flags[i]) for part in parts]
        shared = [level for level in unique(values) if count(set -> level in set, named) > 1]
        isempty(shared) || @warn(
            "BRM prediction: new levels of `$group` occur in rows that differ in which other " *
            "levels are new. Such rows get separate draws of the level's effects: each row has " *
            "the right distribution, sums over them have too little spread.", levels=shared)
    end
end

# The given rows of every column of the table; a scalar, or a column of another
# length, belongs to all of them.
_sb_take_rows(table::NamedTuple, part, n) = map(table) do column
    column isa AbstractVector && length(column) == n ? column[part] :
        column isa AbstractMatrix && size(column, 1) == n ? column[part, :] : column
end
_sb_take_rows(table, part, n) = table[part, :]
