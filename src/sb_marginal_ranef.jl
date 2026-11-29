# ---- Likelihood-inactive margins of a shared `|ID|` block ------------------
#
# A shared `(… | p | g)` bucket samples one correlated block across every
# predictor that names `p`. When a response is omitted from the data, some of
# those predictors may reach no likelihood at all (a joint PK/QT/TGI model fitted
# without QT keeps `qt_base`/`qt_slope` margins that only feed the forward-
# simulated QT response). StanBlocks places variables, not matrix elements, so
# the whole block stayed sampled: the active margins' Cholesky rows mix in the
# inactive margins' standardized draws.
#
# The block's law factorises exactly. Order the margins active-first (the LKJ
# density is exchangeable, so any principal submatrix will do):
#
# - the active `a × a` correlation submatrix of `LKJ(K, eta)` is
#   `LKJ(a, eta + (K - a) / 2)`, the active scales keep their own independent
#   priors, and the active effects are `diag(tau_A) * L_A * z_A`;
# - given the active block, the remaining Cholesky rows follow the onion
#   construction (Lewandowski, Kurowicka & Joe 2009, section 3.2): row
#   `j = a + r` is `[sqrt(y_r) * u_r', sqrt(1 - y_r)]` with
#   `y_r ~ Beta((j - 1) / 2, eta + (K - j) / 2)` and `u_r` uniform on the unit
#   sphere in `j - 1` dimensions, independently of the rows above it. That is the
#   exact conditional law of the `LKJ(K, eta)` completion of `L_A`.
#
# So BRM samples only the active margins (`ranef_correlated_draws_marginal` over
# top-level `<bucket>_active_L` / `<bucket>_active_tau`), and completes the block
# in one generated `ranef_correlated_draws_completion` statement bound to the
# bucket's ORIGINAL name. Its outputs `<bucket>`, `<bucket>_L`, `<bucket>_tau`
# and `<bucket>_z_flat` keep the full program's names, shapes and margin order;
# like any other omitted-response quantity they move to generated quantities.
# The joint law of every output equals the full model's; only the sampled
# coordinates shrink.
#
# Correctness never depends on the activity decision: the split is an exact
# reparametrisation of the same prior, so a margin misjudged inactive only puts
# the completion's draws back into `parameters`. The decision itself comes from
# StanBlocks' traced placement of each target's emitted gather
# (`r_<target>_<bucket suffix>`), read before any held-out or cv mark.

# Marker for the activity probe's own build: no warnings, no held-out marks, no
# further probing.
struct _SBMarginalProbe end


# A bucket the split supports: a plain grouping factor whose block is Gaussian
# with sampled scales (default, configured `sd`/`cor`, centered or not). Student-t
# mixing weights, R2D2-derived scales and known scales or correlations
# (`sd(...) = value`) keep the ordinary full block.
_sb_marginal_eligible(desc, ranef_effect, r2d2_tau) =
    desc isa NamedColumn && isnothing(r2d2_tau) &&
    (isnothing(ranef_effect) ||
     (isnothing(ranef_effect.dist) && !_brm_ranef_has_known(ranef_effect)))


# `(lhs, columns)` for every statement reading `bucket`, or `nothing` when one
# reads it other than as a top-level `lhs = f(bucket[idx, cols])` gather.
function _sb_marginal_gathers(statements, bucket::Symbol, data)
    reads = Tuple{Symbol,Vector{Int}}[]
    for stmt in statements
        _sb_marginal_mentions(stmt, bucket) || continue
        stmt isa Expr && stmt.head === :(=) && stmt.args[1] isa Symbol || return nothing
        refs = Expr[]
        _sb_marginal_bucket_refs!(refs, stmt.args[2], bucket)
        length(refs) == 1 && length(only(refs).args) == 3 || return nothing
        colspec = only(refs).args[3]
        cols = colspec isa Integer ? Int[colspec] :
            colspec isa Symbol && get(data, colspec, nothing) isa AbstractVector{<:Integer} ?
                collect(Int, data[colspec]) : nothing
        isnothing(cols) && return nothing
        # Every other mention must be that one slice.
        _sb_marginal_mentions(stmt.args[2], bucket; skip=only(refs)) && return nothing
        push!(reads, (stmt.args[1], cols))
    end
    reads
end

function _sb_marginal_bucket_refs!(out, x::Expr, bucket)
    x.head === :ref && !isempty(x.args) && x.args[1] === bucket && return push!(out, x)
    foreach(a -> _sb_marginal_bucket_refs!(out, a, bucket), x.args)
    out
end
_sb_marginal_bucket_refs!(out, _, _) = out

# Whether `x` names `bucket` anywhere other than inside `skip` or as the LHS of
# its own `bucket ~ ...` definition.
_sb_marginal_mentions(x::Symbol, bucket; skip=nothing) = x === bucket
function _sb_marginal_mentions(x::Expr, bucket; skip=nothing)
    x === skip && return false
    x.head === :call && length(x.args) == 3 && x.args[1] === :~ && x.args[2] === bucket &&
        return _sb_marginal_mentions(x.args[3], bucket; skip)
    any(a -> _sb_marginal_mentions(a, bucket; skip), x.args)
end
_sb_marginal_mentions(x, bucket; skip=nothing) = false
