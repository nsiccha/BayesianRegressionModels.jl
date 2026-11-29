# ==============================================================================
# population_model.jl — the exact Stan-side population program.
#
# `population_draws` zeroes a grouping factor's random-effect COORDINATES in a
# draw matrix. That is exact for every block the fitted program samples, and it
# cannot touch a block the program draws in generated quantities (an omitted or
# held-out response's block, a prior program): such a block has no coordinate.
#
# `population_model` instead re-emits the program so that each random-effect
# submodel of the selected factors returns its effects multiplied by zero. The
# submodels keep their statements and internal names, and the zeroed return
# still reads every one of them, so StanBlocks places each variable exactly as
# in the fitted program: the population program's `param_unc_names` are the
# fitted program's, and fitted draws evaluate on it unchanged. Every consumer of
# a selected block — sampled or generated — reads exactly zero.
#
# Zeroing the returned effect equals zeroing the standardized draws for every
# family in `_RANEF_FAMILIES`: each returns an effect linear in its draws
# (`C * z`, `scale * xi`, a Student-t level's `sqrt(w) * C * z`, or the centered
# effect itself). So on a block both can address, the population program and
# `population_draws` agree.
#
# An exact total-coefficient block has no zero to return: its population mean is
# `A * beta`, with `beta` the population coefficient that the program recovers
# conditionally in generated quantities. Its predictor reads `Z * (A * beta)`
# instead of `rows_dot_product(total[idx, :], Z)`, which makes the predictor a
# generated quantity, so no likelihood may read it. The program therefore holds
# out every observed response: StanBlocks drops a held-out likelihood from the
# model block, keeps its predictive and pointwise twins in generated quantities,
# and decides parameter activity on the unconditioned program, so every
# coordinate still stays where the fitted program put it.
# ==============================================================================


_sb_population_submodel(head, _mod, block) = error(
    "population_model: block `$(block.binding)` is emitted by an unrecognized ",
    "callee `$(repr(head))`")

# Rewrite the one read of an exact total block's totals by its predictor to the
# block's population mean.
function _sb_population_total!(body::Expr, block::TotalEffectBlock)
    zn = _sb_total_design_name(block.predictor)
    fitted = _sb_total_location(block.binding, block.group_index, zn)
    population = _sb_total_population_location(zn, _sb_total_basis_name(block.predictor),
                                                _sb_total_group_design_name(block.predictor),
                                                block.population, block.group_index)
    hits = Ref(0)
    rewrite(x) = x == fitted ? (hits[] += 1; population) :
        x isa Expr ? Expr(x.head, map(rewrite, x.args)...) : x
    for i in eachindex(body.args)
        body.args[i] = rewrite(body.args[i])
    end
    hits[] == 1 || error(
        "population_model: exact total block `$(block.binding)` is read by its ",
        "predictor $(hits[]) times in the emitted body; expected exactly once (`$fitted`)")
    nothing
end

# A grouped HSGP of a selected grouping (src/grouped_hsgp_blocks.jl). Its
# levels × basis weights block reads `0.0 *` the standardized weights, and a
# hyper-predictor's level effects (`r_sigma` / `r_rho` in the term's submodel)
# read `0.0 *` theirs, so the term is zero on every row and every level sits at
# the population amplitude or length scale, as zero coordinates give in
# `population_draws`. The reads stay, so every coordinate keeps its fitted
# placement. Applying it to an already-population program changes nothing.
_sb_population_zeroed(x) = Meta.isexpr(x, :call, 3) && x.args[1] === :* && x.args[2] === 0.0
_sb_population_zero(x) = _sb_population_zeroed(x) ? x : :(0.0 * $x)
