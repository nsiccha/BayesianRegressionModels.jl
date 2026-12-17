# ---- Shared blocks that stay whole ------------------------------------------
#
# A response without data is a site the model does not condition on. RKBRMI
# states the whole model, and RKPPL's activity analysis finds what no likelihood
# term reaches: the sampler does not fit it, and it is drawn after the fit
# (`rk_generated_draws`). SBBRMI moves the same declarations to generated
# quantities and samples only the read margins of a shared `|ID|` block
# (`sb_marginal_ranef.jl`).
#
# The exact split of a shared `|ID|` block needs a plain Gaussian block with
# sampled scales (`_sb_marginal_eligible`). Any other block that a likelihood
# partly reaches stays sampled whole on SBBRMI: Student-t mixing, R2D2-derived or
# known scales, stratified `gr(g, by=b)` and predictors joining several grouping
# columns. RK then states the same whole block, so both backends sample one law
# on one layout.

# Whether SBBRMI samples block `key` whole when a likelihood reaches part of it.
function _rk_block_stays_whole(@nospecialize(brmi::BRMI), context, key, bucket, margins)
    _sb_bucket_joins_columns(bucket) && return true
    specs = ranef_effect_priors(brmi)
    r2d2_scales = any(s -> s.class === :sd && s.family === r2d2 && s.id === first(key), specs) ||
        any(p -> isnothing(p.predictor), r2d2_priors(brmi)) ||
        let scoped = Set(p.predictor for p in r2d2_priors(brmi))
            !isempty(scoped) && all(m -> m.predictor in scoped, margins)
        end
    direct = [s for s in specs if s.id === first(key) && !(s.class === :sd && s.family === r2d2)]
    overrides = isempty(direct) ? Dict() : _brm_resolve_ranef_effect_overrides(direct,
        Dict(key => margins); prefix="RK backend")
    !_sb_marginal_eligible(bucket.group_desc, get(overrides, key, nothing),
        r2d2_scales ? true : nothing)
end

# The declarations of the shared block `|id|` (`decls`) that RK states as the
# completion of the others: those of the predictors no likelihood term reads
# (`inactive`, `_rk_split_predictors`), when the block is one SBBRMI splits too
# and other predictors of it are read. The read margins are then the exact
# marginal block, `LKJ(a, eta + (K - a) / 2)` with their own scales, and the
# sampler fits those alone; the remaining margins are drawn given them
# (`_rk_ast_group_completion!`). The law is the whole block's either way
# (src/sb_marginal_ranef.jl). A block whose levels are correlated
# (`gr(g; cor=...)`) and a keyed collection's member block stay whole.
Base.@nospecializeinfer function _rk_block_remaining(@nospecialize(brmi::BRMI), context, id, decls,
        inactive)
    whole = empty(decls)
    isempty(inactive) && return whole
    rest = [d for d in decls if d.predictor in inactive]
    (isempty(rest) || length(rest) == length(decls)) && return whole
    any(d -> !isnothing(_brm_declaration_level_cor(d)), decls) && return whole
    any(v -> v isa _BRMMemberCodes && v.id === id, values(context.data)) && return whole
    for (key, bucket) in _sb_collect_id_buckets(context)
        first(key) === id || continue
        _rk_block_stays_whole(brmi, context, key, bucket, _sb_id_bucket_margins(bucket)) &&
            return whole
    end
    rest
end

# The group declarations of `predictors` and, for a block that stays whole, those
# of its other predictors.
Base.@nospecializeinfer function _rk_block_declarations(@nospecialize(brmi::BRMI), context, predictors)
    declarations = context.group_declarations
    all(d -> d.predictor in predictors, declarations) && return collect(declarations)
    planned = Set{Symbol}(d.id for d in declarations if d.predictor in predictors &&
        d.id !== nothing && !d.uncorrelated)
    whole = Set{Symbol}()
    if !isempty(planned)
        for (key, bucket) in _sb_collect_id_buckets(context)
            first(key) in planned || continue
            _rk_block_stays_whole(brmi, context, key, bucket, _sb_id_bucket_margins(bucket)) &&
                push!(whole, first(key))
        end
    end
    [d for d in declarations if d.predictor in predictors || (d.id !== nothing && d.id in whole)]
end
