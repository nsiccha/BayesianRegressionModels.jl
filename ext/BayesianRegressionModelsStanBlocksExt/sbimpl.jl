# Moved from src/sbimpl.jl: the definitions that use StanBlocks.

popefs = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop ~ std_normal(; n=n_covariates)
    return X * beta_pop
end

# Population effects with coefficient-specific Normal priors. Kept as a
# sibling of `popefs` so the default submodel (and every downstream direct use
# of it) remains byte-for-byte unchanged. The caller supplies one location and
# scale per design column; StanBlocks keeps the same prefixed `beta_pop` vector
# parameter name as the default submodel.
_popefs_normal = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop ~ normal(beta_loc, beta_scale; n=n_covariates)
    return X * beta_pop
end

# Base for coefficient-wise prior ASTs. The typed declaration fixes the one
# vector identity (`beta_pop`) while a configured `SlicModel` supplies one
# sampling statement per element.
_popefs_generic = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop::vector[n_covariates]
    return X * beta_pop
end

# Coefficient-returning siblings of `popefs` / `_popefs_normal`. Identical
# parameters and identical priors; the ONLY difference is that they return
# `beta_pop` instead of `X * beta_pop`, which is what Stan's fused
# `normal_id_glm_lpdf` wants (it takes the design matrix and the coefficients
# separately and never materialises the product on the autodiff tape).
# Siblings rather than a flag on the originals so every unfused path keeps its
# emission byte for byte. Selected only by `_sb_fuse_normal_id_glm!` below.
#
# LOCKSTEP: `_brm_declaration_role` (`descriptor.jl`) maps population-block
# submodel names to the `:population_effect` role, which is what carries the
# `popcoefnames` labels onto the posterior columns. A name added here that is
# not added there silently drops those labels.
_popefs_coefs = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop ~ std_normal(; n=n_covariates)
    return beta_pop
end

_popefs_normal_coefs = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop ~ normal(beta_loc, beta_scale; n=n_covariates)
    return beta_pop
end

_popefs_generic_coefs = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_pop::vector[n_covariates]
    return beta_pop
end

# Class-block population effects (a concise `CategoricalLogit(@brm(formula))`,
# `_brm_class_logits`): one coefficient per design column and non-reference
# class, `matrix[n_covariates, n_classes]`, returned as `X * beta_pop`, one
# linear predictor column per class. `n_classes` is Stan data (the response's
# level count minus one), so one Stan program serves every class count. The
# coefficients are sampled flat, column-major (`beta_flat[j + (t - 1) * P]` is
# column `j`'s coefficient in class `t + 1`), as `ranef_correlated`'s `z_flat`.
_popefs_classes = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_flat ~ std_normal(; n=n_covariates * n_classes)
    beta_pop = to_matrix(beta_flat, n_covariates, n_classes)
    return X * beta_pop
end

# The same block with a Normal law per design column, shared by its classes.
_popefs_classes_normal = StanBlocks.@slic begin
    n_covariates = dims(X)[2]
    beta_flat ~ normal(to_vector(rep_matrix(beta_loc, n_classes)),
                       to_vector(rep_matrix(beta_scale, n_classes));
                       n=n_covariates * n_classes)
    beta_pop = to_matrix(beta_flat, n_covariates, n_classes)
    return X * beta_pop
end

const _SB_VECTOR_PRIOR_CACHE = Dict{Tuple{String,Tuple},StanBlocks.ValueFamily}()

# Coordinate semantics of every generated vector-prior family, keyed by the
# family object: the actual scalar family, its argument count and its numeric
# bounds per coordinate. Descriptions read this record under `_SB_GEN_LOCK`
# instead of parsing a generated name or body.
const _SB_VECTOR_PRIOR_COORDINATES = IdDict{StanBlocks.ValueFamily,Tuple}()

const _SB_MIXTURE_CACHE = Dict{Tuple{String,Tuple},StanBlocks.ValueFamily}()

# The membership function and component count of every generated mixture
# family, keyed by the family object, so the descriptor recognizes a mixture
# observation by its family instead of parsing a generated name.
const _SB_MIXTURE_MEMBERSHIP = IdDict{StanBlocks.ValueFamily,NamedTuple}()

# Every generated membership function and its component count, so the
# descriptor recognizes a membership output by the function computing it.
const _SB_MIXTURE_MEMBERSHIP_FUNCTIONS = IdDict{StanBlocks.ValueUDF,Int}()

function _sb_vector_prior_family(priors; positive::Bool=true, mod::Module=Main)
    calls, actuals, shape, argkinds = _sb_vector_prior_parts(priors; positive, mod)
    selectors = [_sb_vector_prior_selector(c.dist, mod) for c in calls]
    # The generated RNG body embeds each selector as a function VALUE, so the
    # cache key must distinguish same-named families defined in different
    # consumer modules.
    owner_key = map(s -> (nameof(s), Symbol(parentmodule(s))), selectors)
    key = repr((positive, shape, owner_key))
    # Printed module names are not identities: separate module objects can
    # share a name. Keep the stable spelling for emitted names, but cache by
    # the actual callable values as well.
    cache_key = (key, Tuple(selectors))
    # The generated UDF must trace where its density companions resolve:
    # StanBlocks traces a value family's body in its defining module's
    # context (builtin -> defining-mod -> Main), so a density head naming a
    # consumer `@deffun` triad resolves only in the triad's module, while a
    # head naming a BRM-owned composed family (e.g. `brm_affine`) resolves
    # only in BRM. Builtin and Main families resolve in every context and
    # constrain nothing, so the all-builtin and Main shapes keep their
    # historical BRM home byte for byte. Mixed owners have no single home
    # and fail loudly rather than emitting an unresolvable program.
    required = Set{Module}()
    for s in selectors
        o = parentmodule(s)
        (o === StanBlocks || o === Main || parentmodule(o) === StanBlocks) && continue
        push!(required, o)
    end
    length(required) > 1 && error(
        "sbimpl: vector-prior families $(join(unique!(map(nameof, selectors)), ", ")) ",
        "span modules $(join(sort!(map(string, collect(required))), ", ")); one ",
        "generated family has a single definition site, so a heterogeneous ",
        "vector prior cannot mix custom families from different modules ",
        "(StanBlocks builtins compose with anything).")
    home = isempty(required) ? (@__MODULE__) : (only(required))
    family = lock(_SB_GEN_LOCK) do
        get!(_SB_VECTOR_PRIOR_CACHE, cache_key) do
        stem = Symbol(:brm_vector_prior_, _sb_stable_fingerprint(key))
        lpdf, lpdfs, rng = Symbol(stem, :_lpdf), Symbol(stem, :_lpdfs), Symbol(stem, :_rng)
        typed = [argkinds[i] === :selector ? Symbol(:arg_, i) :
                 Expr(:(::), Symbol(:arg_, i), :real) for i in eachindex(actuals)]
        # The family's support becomes the parameter declaration's bounds, and
        # it carries every coordinate's bound (`_sb_vector_prior_bound`;
        # positive blocks always bound below), so Stan's constraining transform
        # enforces each one and the density needs no guard for any of them.
        declared_lower = _sb_vector_prior_bound([c.lower for c in calls], -Inf)
        declared_upper = _sb_vector_prior_bound([c.upper for c in calls], Inf)
        densities = Any[]; draws = Any[]
        for (i, c) in enumerate(calls)
            distname = c.dist isa Symbol ? c.dist : nameof(c.dist)
            # StanBlocks' flat token is a parameter declaration with no density
            # contribution, so it has no Stan flat_lpdf builtin to call from a
            # generated whole-vector prior. Retain the coefficient (its bounds
            # live on the declaration) while contributing the exact constant zero.
            push!(densities, distname === :flat ? 0.0 :
                Expr(:call, Symbol(distname, :_lpdf), Expr(:ref, :x, i), c.names...))
            selector, names = _sb_vector_prior_draw(selectors[i], c.names)
            # StanBlocks' functions themselves: the body is traced in `home`,
            # which may be the caller's module and see no name of this one.
            push!(draws, isnothing(c.lower) && isnothing(c.upper) ?
                Expr(:call, :predictive, selector, names...) :
                isnothing(c.lower) ?
                    Expr(:call, StanBlocks.upper_conditioning_rng, selector, c.upper, names...) :
                isnothing(c.upper) ?
                    Expr(:call, StanBlocks.lower_conditioning_rng, selector, c.lower, names...) :
                    Expr(:call, StanBlocks.conditioning_rng, selector, c.lower, c.upper, names...))
        end
        total = foldl((a,b)->Expr(:call, :+, a, b), densities)
        point = Any[:(@stan_assert n == $(length(calls))), :(out::vector[n])]
        append!(point, [:(out[$i] = $(densities[i])) for i in eachindex(calls)])
        push!(point, :out)
        drawbody = Any[:(@stan_assert n == $(length(calls))), :(out::vector[n])]
        append!(drawbody, [:(out[$i] = $(draws[i])) for i in eachindex(calls)])
        push!(drawbody, :out)
        density_def = :($lpdf(x::vector[n], $(typed...))::real = begin
            $total
        end)
        pointwise_def = :($lpdfs(x::vector[n], $(typed...))::vector[n] =
            $(Expr(:block, point...)))
        rng_def = :($rng(vector[n], $(typed...))::vector[n] =
            $(Expr(:block, drawbody...)))
        support = Pair{Symbol,Any}[]
        isnothing(declared_lower) || push!(support, :lower => declared_lower)
        isnothing(declared_upper) || push!(support, :upper => declared_upper)
        generated = StanBlocks.ValueFamily(stem, :lpdf,
            _sb_anchor_slic_macrocalls!(density_def),
            _sb_anchor_slic_macrocalls!(pointwise_def),
            _sb_anchor_slic_macrocalls!(rng_def), home; support=(; support...))
        _SB_VECTOR_PRIOR_COORDINATES[generated] = Tuple(
            (; family=selectors[i], arguments=length(c.names), lower=c.lower, upper=c.upper)
            for (i, c) in enumerate(calls))
        generated
        end
    end
    family, actuals, any(c -> c.cut, calls)
end

# The call of a generated family. Where a declared bound cuts mass off a law
# that reads a name (`cut`), the call is `restricted` to the family's own
# support. The fitted density stays the family's. Without a response, StanBlocks
# keeps the vector and what it reads sampled if a parameter moves the missing
# mass: a draw given those parameters would drop its weight on them. If every
# argument is data, it draws as before.
function _sb_vector_prior_call(family, args, nvalue, cut::Bool)
    size = Expr(:kw, :n, nvalue)
    cut || return Expr(:call, family, Expr(:parameters, size), args...)
    support = (Expr(:kw, side, bound) for (side, bound) in pairs(family.support))
    Expr(:call, StanBlocks.restricted, Expr(:parameters, size, support...), family, args...)
end

# The family and arguments a coordinate's draw conditions on its declared
# bounds. A `truncated` law gives the family it truncates: its own bounds are
# among the declared ones, and StanBlocks conditions no conditioned law.
function _sb_vector_prior_draw(selector, names)
    selector === StanBlocks.conditioning && return first(names), names[4:end]
    selector in (StanBlocks.lower_conditioning, StanBlocks.upper_conditioning) &&
        return first(names), names[3:end]
    selector, names
end

_sb_vector_prior_coordinates(family::StanBlocks.ValueFamily) =
    lock(() -> get(_SB_VECTOR_PRIOR_COORDINATES, family, nothing), _SB_GEN_LOCK)

# Coefficient priors: `(; model, inputs)`, the configured base and the
# `kwarg => name` pairs its caller passes so the prior can read the caller's
# names (data fields, constants, sampled scalars). Each prior is one
# coefficient's, so an array-valued argument is refused as on the plain
# Normal path (`_brm_normal_effect_args`) instead of vectorising over the block.
function _sb_vector_priors(base::StanBlocks.SlicModel, target::Symbol, priors;
                            mod::Module=base.mod, matrix_inputs=nothing)
    for prior in priors
        isnothing(prior) || !any(_brm_is_array_value, getargs(prior)) || error(
            "sbimpl: each coefficient's `$(sprint(_show_call_head, getf(prior)))` " *
            "prior needs scalar arguments; index or reduce an array-valued " *
            "argument explicitly, or read one value per coefficient with " *
            "`effect(lp, block) .~ $(sprint(_show_call_head, getf(prior))).(...)`")
    end
    declaration = only(node for node in base.model.args if node isa Expr &&
        node.head === :(::) && node.args[1] === target)
    prior = _sb_vector_prior_statement(target, target, priors, length(priors);
                                       positive=false, mod, scope=base.mod,
                                       declaration=deepcopy(declaration), matrix_inputs)
    _sb_merge_bound_vector_prior(base, prior)
end

# The merged statement is traced in the base's own scope, so the caller names
# its arguments read arrive as `brm_prior_input_<name>` kwargs, as a
# term-owned prior's do (`_sb_term_model_call`). Unbound, the base resolved
# them in BRM's module instead: a data field failed to trace ("Could not find
# wscale in model"), and one named like a BRM-visible function (`scale`)
# silently became that function. Passed under their own names they would
# rebind the base's: `sd(:, ID) ~ Exponential(tau)` turned the block's `tau`
# into an input, and `Exponential(nu)` on a Student-t block silently read its
# degrees of freedom.
function _sb_merge_bound_vector_prior(base::StanBlocks.SlicModel, prior)
    statement = prior.statement
    rhs = _sb_bind_vector_prior_inputs(statement.args[3], prior.dependencies)
    (; model=Base.merge(base, Expr(:call, :~, statement.args[2], rhs)),
       inputs=[_sb_term_prior_input(d) => d for d in prior.dependencies])
end

# Margins that are all StanBlocks builtin univariate families, as native
# statements. Stan's univariate builtins vectorise over their hyperparameters as
# well as their variate, so each maximal run of consecutive margins sharing one
# family and one support is one block whose differing hyperparameters are a
# vector literal (a hyperparameter shared by the run stays scalar):
# `target ~ exponential([1.5, 3.0, 5.0]; n=n, lower=0.0)`. Several runs are laid
# end to end with StanBlocks' `vcat` prior family, which emits one statement per
# block and folds every coordinate's support into the one declaration:
# `target ~ vcat(exponential([1.5, 3.0]; lower=0.0), normal(0.0, 0.5; lower=0.0))`.
# `nothing` when any margin is custom, composed or `flat`; those keep the
# generated family. A `vcat` call names no size, so that statement's LHS
# declares it: `declaration` (the target's existing typed declaration), else
# `target::vector[nvalue]`, which keeps the plan's `dimension`.
function _sb_native_vector_prior(target::Symbol, priors, nvalue; positive::Bool, mod::Module=Main,
                                 matrix_inputs=nothing,
                                 declaration=Expr(:(::), target, Expr(:ref, :vector, nvalue)))
    length(priors) > 1 || return nothing
    all(prior -> _brm_distribution_shape(prior) ==
            (Distributions.Univariate, Distributions.Continuous), priors) || return nothing
    calls, actuals, _, argkinds = _sb_vector_prior_parts(priors; positive, mod)
    all(c -> c.dist isa Symbol && c.dist !== :flat && _sb_is_slic_builtin(c.dist),
        calls) || return nothing
    all(==(:real), argkinds) || return nothing
    offsets = cumsum([0; [length(c.names) for c in calls]])
    same_block(a, b) = a.dist === b.dist && length(a.names) == length(b.names) &&
        isequal(a.lower, b.lower) && isequal(a.upper, b.upper)
    runs = UnitRange{Int}[]
    for i in eachindex(calls)
        if !isempty(runs) && same_block(calls[last(last(runs))], calls[i])
            runs[end] = first(runs[end]):i
        else
            push!(runs, i:i)
        end
    end
    blocks = map(runs) do run
        reference = calls[first(run)]
        args = map(eachindex(reference.names)) do j
            column = Any[actuals[offsets[i] + j] for i in run]
            whole = matrix_inputs === nothing ? nothing : _brm_prior_vector_argument(column, matrix_inputs)
            whole !== nothing ? whole : allequal(column) ? first(column) : Expr(:vect, column...)
        end
        # One run covers the whole vector and is sized by the caller's `n`.
        # A `vcat` block's length is its own: a vector-literal argument sizes
        # it, otherwise `n` does, and a lone scalar call is one coordinate.
        n = length(runs) == 1 ? nvalue :
            length(run) > 1 && !any(a -> Meta.isexpr(a, :vect) ||
                (matrix_inputs !== nothing && a isa Symbol && get(matrix_inputs, a, nothing) isa AbstractVector), args) ?
                length(run) : nothing
        kws = Any[]
        isnothing(n) || push!(kws, Expr(:kw, :n, n))
        isnothing(reference.lower) || push!(kws, Expr(:kw, :lower, reference.lower))
        isnothing(reference.upper) || push!(kws, Expr(:kw, :upper, reference.upper))
        # A bounded block is `restricted`: the family's plain kernel on the
        # bounds, also inside StanBlocks' `vcat` (`_sb_restricted_prior!`).
        isempty(kws) ? Expr(:call, reference.dist, args...) :
            isnothing(reference.lower) && isnothing(reference.upper) ?
                Expr(:call, reference.dist, Expr(:parameters, kws...), args...) :
                Expr(:call, StanBlocks.restricted, Expr(:parameters, kws...),
                     reference.dist, args...)
    end
    rhs = length(blocks) == 1 ? only(blocks) : Expr(:call, :vcat, blocks...)
    dependencies = Set{Symbol}()
    foreach(arg -> _sb_vector_prior_dependencies!(dependencies, arg), actuals)
    (; statement=Expr(:call, :~, length(blocks) == 1 ? target : declaration, rhs),
       dependencies=sort!(collect(dependencies)))
end

function _sb_vector_positive_priors(base::StanBlocks.SlicModel,
                                    target::Symbol, priors;
                                    mod::Module=base.mod)
    source = only(node for node in base.model.args if node isa Expr &&
        ((node.head === :(::) && node.args[1] === target) ||
         (node.head === :call && node.args[1] === :~ && node.args[2] === target)))
    lhs = source.head === :(::) ? deepcopy(source) : target
    nvalue = length(priors)
    if source.head === :call
        params = findfirst(a -> a isa Expr && a.head === :parameters, source.args[3].args)
        if !isnothing(params)
            nkw = findfirst(k -> k isa Expr && k.head === :kw && k.args[1] === :n,
                            source.args[3].args[params].args)
            isnothing(nkw) || (nvalue = source.args[3].args[params].args[nkw].args[2])
        end
    end
    prior = _sb_vector_prior_statement(lhs, target, priors, nvalue;
                                       positive=true, mod, scope=base.mod)
    _sb_merge_bound_vector_prior(base, prior)
end

cdirichlet = StanBlocks.@slic begin
    increments ~ dirichlet(alpha)
    return cumulative_sum(increments)
end

c0dirichlet = StanBlocks.@slic begin
    increments ~ dirichlet(alpha)
    return cumulative_sum(increments) - increments[1]
end

c01dirichlet = StanBlocks.@slic begin
    increments ~ dirichlet(alpha)
    return append_row(0., cumulative_sum(increments))
end

# Monotonic effect contrast (Buerkner & Charpentier 2018). Returns the per-obs
# contrast vector; the walker hcat's it as one column of X_pop so popefs
# supplies the free beta (the free-beta `mo` variant, not `mo1`).
# Named `_sb_mo` to avoid clashing with the marker function `mo`.
# The Dirichlet concentration arrives as DATA rather than being built inline,
# so `simplex(<lp|:>, mo1(c)) ~ Dirichlet(...)` configures this ONE submodel
# instead of selecting a second copy of it. Julia supplies `rep_vector(1., K-1)`
# when the formula says nothing, which is the density the inline form had.
_sb_mo = StanBlocks.@slic begin
    simplex_incr :: simplex[dims(alpha)[1]] ~ dirichlet(alpha)
    return cumulative_sum(append_row(0., simplex_incr))[x]
end

# (1 | g) random intercept: the scalar grouped-normal + 1x1 Cholesky
# collapse: log_scale ~ N(0,1), L[1,1] = exp(log_scale);
# xi ~ N(0,1), values = L[1,1] * xi;
# per-obs contribution is values[group_idx]. No LKJ needed at n=1.
#
# `n_groups` is an ordinary kwarg, so the CALLER picks the size expression and
# any cv taint rides in with it -- see the cv-contagion note below
# `ranef_correlated_draws`. That is why there is no `_cv` sibling.
ranef_intercept = StanBlocks.@slic begin
    log_scale ~ std_normal()
    xi ~ std_normal(; n=n_groups)
    return exp(log_scale) * xi[group_idx]
end

# One continuous random slope. This is the scalar sibling of the correlated
# block: correlation is vacuous at K=1, so the marginal scale is sampled directly
# and there is no 1x1 LKJ declaration or its normalizing constant.
ranef_slope = StanBlocks.@slic begin
    tau ~ std_normal(; n=1, lower=0.0)
    xi ~ std_normal(; n=n_groups)
    return tau[1] * (xi[group_idx] .* Z[:, 1])
end

# Draw-returning sibling used by multi-membership intercepts. The caller keeps
# `group_idx=` in the declaration metadata (for ranef_blocks) but performs the
# many-to-one weighted gather with `multi_membership_intercept` below.
ranef_intercept_draws = StanBlocks.@slic begin
    log_scale ~ std_normal()
    xi ~ std_normal(; n=n_groups)
    return exp(log_scale) * xi
end

# Correlated random effects for K terms x G groups. brms-style (1 + x + y | g).
# Non-centered parameterization:
#   L      ~ lkj_corr_cholesky(1, K)         # K x K Cholesky factor
#   tau    ~ half-std_normal(; n=K)          # per-term marginal scales
#   z_flat ~ std_normal(; n=K*n_groups)      # one standardised vector
#   z      = to_matrix(z_flat, K, n_groups)
#   b      = (diag_pre_multiply(tau, L) * z)'   # n_groups x K correlated draws
# Per-row contribution = Z[i, :] . b[group_idx[i], :], returned as a length-n
# vector via rows_dot_product. Note: `(1 | g) + (0 + x | g)` and `(1 + x | g)`
# are equivalent -- the walker merges everything sharing a group symbol into
# one correlated block.
#
# FLAT, not a plate, and `n_groups` is an ordinary kwarg -- the same shape
# `ranef_correlated_draws` below uses, for the same two reasons (see the
# cv-contagion note there): the CALLER picks the size expression so one submodel
# serves both the ordinary and the cv-contagious case, and the flat spelling
# samples `z` in one vectorised `std_normal()` call rather than `n_groups`
# per-cell calls in a loop.
#
# This path WAS a plate (StanBlocks devibe 9210b05). It is not any more. The
# pre-`0421b28` plate could not carry cv sizing, which forced a duplicate
# `ranef_correlated_cv` differing only in one size expression. StanBlocks has
# since closed that gap, but this flat spelling remains deliberate: the caller
# supplies the size, one submodel serves ordinary and cv builds, and `z` is
# sampled in one vectorised statement rather than per-cell calls. StanBlocks
# now hoists loop-invariants out of plate bodies itself (snag
# `benchmarked-brm-20aa0361` item 1, landed `94a71a0`), which closed about half
# of the measured plate gap, and the residual is the per-call Cholesky logdet
# that a plate cannot avoid at all (item 2, still open).
#
# EMITTED-STAN CHANGE: the sampled parameter is now `<binding>_z_flat`
# (`vector[K*n_groups]`) where it was `<binding>_b_cols_z`
# (`matrix[K, n_groups]`). Models on this path recompile, and their unconstrained
# coordinate NAMES change from `<p>.<t>.<g>` to `<p>.<i>`, i = t + (g-1)*K.
# Consumers that resolve coordinates through `ranef_blocks` / `ranef_coordinates`
# (src/prediction.jl) follow automatically; one that hardcoded the parameter name
# does not. The column-major layout is unchanged, so the VALUES are the same.
ranef_correlated = StanBlocks.@slic begin
    L      ~ lkj_corr_cholesky(1.; n=n_terms)
    tau    ~ std_normal(; n=n_terms, lower=0.)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    b = (diag_pre_multiply(tau, L) * z)'   # n_groups x n_terms
    return rows_dot_product(Z, b[group_idx, :])
end

# Cross-formula correlated ranef draws for brms-style `(e | ID | g)` buckets.
# Same parameterization as `ranef_correlated` but returns the raw per-group
# matrix `b` (n_groups x n_terms) so multiple sub-formulas can each slice out
# their own column(s) and apply their own Z separately.
#
# FLAT, not a plate, and there is deliberately NO `_cv` sibling: `n_groups` is
# an ordinary kwarg, so the CALLER picks the size expression and the cv taint
# rides in with it. `_sb_emit_id_bucket_sampling!` passes the data scalar
# `n_<g>` by default and `maximum(<g>_idx)` for a group in `cv_groups`; in the
# latter case a `maybecv(:<g>_idx)` mark reaches the declared size and the whole
# block flips to a generated-quantities re-draw. One submodel serves both.
#
# Flat is deliberate now that plate-outer cv routing works (`0421b28`): the
# caller-supplied size keeps one submodel for ordinary and cv builds, and the
# measured flat floor is faster -- one vectorised `z_flat ~ std_normal()`
# instead of n_groups per-cell calls (1.6x fewer us/gradient at n_groups=200,
# 3.3x at n_groups=1000; identical log-density and gradients to ~1e-14).
ranef_correlated_draws = StanBlocks.@slic begin
    L      ~ lkj_corr_cholesky(1.; n=n_terms)
    tau    ~ std_normal(; n=n_terms, lower=0.)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    return (diag_pre_multiply(tau, L) * z)'   # n_groups x n_terms
end

# Open-prior siblings for configured random-effect scales. A homogeneous native
# prior stays one vectorised Stan sampling statement; heterogeneous or custom
# priors use a generated family with one scalar density per margin. In both
# cases the retained positive bound preserves Stan's constrained-parameter
# kernel semantics; it does not insert a truncation normalizer.
ranef_correlated_draws_generic = StanBlocks.@slic begin
    L ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    tau ~ std_normal(; n=n_terms, lower=0.0)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    return (diag_pre_multiply(tau, L) * z)'
end

function _sb_student_t_ranef(base::StanBlocks.SlicModel, family::Symbol)
    shape = get(_SB_STUDENT_T_RANEF_SHAPES, family, nothing)
    isnothing(shape) && error(
        "sbimpl: Student-t random effects are not implemented for the " *
        "`$family` emission")
    body = deepcopy(base.model)
    at = _sb_student_t_mix!(Val(shape), body, family)
    insert!(body.args, at, :(w ~ inv_gamma(0.5 * nu, 0.5 * nu; n=n_groups)))
    _sb_slic(body, base.data, base)
end

# The emitted Student-t families, derived once from their Gaussian bases. A
# bucket with configured `sd(...)` priors merges them into the generic one.
ranef_correlated_draws_student_t =
    _sb_student_t_ranef(ranef_correlated_draws, :ranef_correlated_draws)

ranef_correlated_draws_generic_student_t =
    _sb_student_t_ranef(ranef_correlated_draws_generic, :ranef_correlated_draws_generic)

# ---- Redrawn levels of a joined `|ID|` block --------------------------------
#
# A shared `|ID|` block whose predictors join several grouping columns by label
# (`_sb_emit_joint_id_bucket!`) has one level per joint label and one margin per
# predictor coefficient. `resample_groups` naming some of its columns redraws
# the margins those columns' predictors read, for every label the replay rows
# of those columns name, while the fitted block stays a parameter and the other
# (kept) columns read it as fitted. The margins are reordered by `order` so the
# `n_kept` margins the kept columns read come first; `P` is the lower Cholesky
# factor of the block's covariance in that order. A redrawn label that is a
# fitted joint level (`pos[j] > 0`) keeps its fitted kept margins `b_K` and draws
# the redrawn ones given them: with `z_K = P_KK^-1 b_K`, `x = P [z_K; e_R]` has
# `x_K = b_K` and `x_R = P_RK z_K + P_RR e_R ~ N(S_RK S_KK^-1 b_K, S_RR - S_RK
# S_KK^-1 S_KR)`, the exact conditional. A label the fit did not see draws every
# margin, `x = P e`. A Student-t block's level weight scales the Gaussian law:
# the fitted weight of a fitted level, a fresh draw for a new one. Returns the
# `Q x T` effects in the block's own margin order.
StanBlocks.@deffun begin
    joint_level_redraw(fitted::matrix[G, T], tau::vector[T], L::matrix[T, T],
                       eta::vector[QT], w_fit::vector[G], w_new::vector[Q],
                       pos::int[Q], order::int[T], n_kept::int)::matrix[Q, T] = begin
        S = multiply_lower_tri_self_transpose(diag_pre_multiply(tau, L))
        Sp::matrix[T, T]
        for a in 1:T
            for c in 1:T
                Sp[a, c] = S[order[a], order[c]]
            end
        end
        P = cholesky_decompose(Sp)
        Pk::matrix[n_kept, n_kept]
        for a in 1:n_kept
            for c in 1:n_kept
                Pk[a, c] = P[a, c]
            end
        end
        out::matrix[Q, T]
        z::vector[T]
        bk::vector[n_kept]
        w::vector[Q]
        for j in 1:Q
            for a in 1:T
                z[a] = eta[(j - 1) * T + a]
            end
            w[j] = w_new[j]
            if pos[j] > 0
                w[j] = w_fit[pos[j]]
                for a in 1:n_kept
                    bk[a] = fitted[pos[j], order[a]] / sqrt(w[j])
                end
                zk = mdivide_left_tri_low(Pk, bk)
                for a in 1:n_kept
                    z[a] = zk[a]
                end
            end
            x = sqrt(w[j]) * (P * z)
            for a in 1:T
                out[j, order[a]] = x[a]
            end
        end
        out
    end
end

# The redraw statement of a Gaussian block (`fitted` is the block's effects,
# `n_fitted` its level count) and of a Student-t one (`w_fit` its level weights,
# `nu` its degrees of freedom). `n_groups` is the replay's count of redrawn
# labels, the cv-tainted size that moves `eta` (and `w`) to generated quantities.
_sb_joint_level_redraw = StanBlocks.@slic begin
    eta ~ std_normal(; n=n_terms * n_groups)
    return joint_level_redraw(fitted, tau, L, eta, rep_vector(1.0, n_fitted),
                              rep_vector(1.0, n_groups), fitted_pos, order, n_kept)
end

_sb_joint_level_redraw_student_t = StanBlocks.@slic begin
    w ~ inv_gamma(0.5 * nu, 0.5 * nu; n=n_groups)
    eta ~ std_normal(; n=n_terms * n_groups)
    return joint_level_redraw(fitted, tau, L, eta, w_fit, w, fitted_pos, order, n_kept)
end

function _sb_single_margin_ranef(base::StanBlocks.SlicModel; strict::Bool=true)
    # Read-only: `rewrite` builds fresh `Expr` nodes and shares the leaves. A
    # configured family's body holds values (a custom prior's `ValueUDF`, which
    # references a module), so it cannot be `deepcopy`d.
    body = base.model
    factors = Set{Symbol}()
    for stmt in body.args
        Meta.isexpr(stmt, :call) && stmt.args[1] === :~ &&
            _sb_holds_lkj_law(stmt.args[3]) || continue
        name = _sb_bound_name(stmt.args[2])
        if !(name isa Symbol)
            strict || return nothing
            error("sbimpl: `$(stmt)` holds the correlation factor under a left " *
                  "side the single-margin transform does not recognise")
        end
        push!(factors, name)
    end
    isempty(factors) && return base
    rewrite(x) = x
    function rewrite(x::Expr)
        if Meta.isexpr(x, :call) && x.args[1] === :diag_pre_multiply &&
           length(x.args) == 3 && x.args[3] in factors
            return Expr(:call, :diag_matrix, rewrite(x.args[2]))
        end
        if Meta.isexpr(x, :block)
            kept = Any[]
            for stmt in x.args
                # The factor's own statement, and a cell alias of one stratum's factor.
                Meta.isexpr(stmt, :call) && stmt.args[1] === :~ &&
                    _sb_bound_name(stmt.args[2]) in factors && continue
                if Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol &&
                   Meta.isexpr(stmt.args[2], :ref) && stmt.args[2].args[1] in factors
                    push!(factors, stmt.args[1])
                    continue
                end
                push!(kept, rewrite(stmt))
            end
            return Expr(:block, kept...)
        end
        Expr(x.head, map(rewrite, x.args)...)
    end
    body = rewrite(body)
    reads(x) = x isa Symbol ? x in factors : x isa Expr && any(reads, x.args)
    if reads(body)
        strict || return nothing
        error("sbimpl: a random-effect family reads its correlation factor " *
              "($(join(sort!(collect(factors)), ", "))) other than through " *
              "`diag_pre_multiply(tau, L)`; its single-margin form is not derived")
    end
    _sb_slic(body, base.data, base)
end

_sb_ranef_model(model::StanBlocks.SlicModel, n_terms::Integer) = n_terms == 1 ?
    _sb_single_margin_ranef(model) : model

# ---- R2D2: derived random-effect scales -----------------------------------
#
# The `effect(..., :) ~ r2d2(...)` family DERIVES the marginal scale
# `sqrt((1 - R2) * tau_bsv^2)` instead of sampling it, so these siblings take
# `tau` (resp. `scale`) as an ordinary caller-supplied kwarg. Everything else --
# the LKJ factor, the standardised draws, the column-major layout -- is
# identical to the sampled-scale families above, which is what keeps the
# all-or-nothing rule of decision `1db6zkr` cheap: a bucket either passes a
# fully derived `tau` vector here, or keeps sampling it over there. `L` stays
# free and shared in both: R2D2 constrains marginal variances and says nothing
# about cross-predictor correlation.
ranef_correlated_draws_r2d2 = StanBlocks.@slic begin
    L      ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    return (diag_pre_multiply(tau, L) * z)'
end

# ---- Known scales and correlations ----------------------------------------
#
# `sd(lp, ID) = value` / `cor(:, ID) = R` hold a shared block's marginal scales
# or correlation at known values (nlmixr2's `fix()` on an omega). Like the
# R2D2 sibling above, these take `tau` as a caller-supplied kwarg: the caller
# passes a data vector when every scale is known, the sampled scale vector when
# none is, and their scatter (`brm_scatter_margins`) when the block mixes
# them. A known correlation also passes its data Cholesky factor `L`. The
# standardised draws and the column-major layout are those of
# `ranef_correlated_draws`. Separate names (not the R2D2 one) keep the family
# metadata of `src/prediction.jl` and the descriptions honest.
ranef_correlated_draws_known_scale = StanBlocks.@slic begin
    L      ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    return (diag_pre_multiply(tau, L) * z)'
end

ranef_correlated_draws_known_cor = StanBlocks.@slic begin
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    return (diag_pre_multiply(tau, L) * z)'
end

ranef_correlated_draws_known_scale_student_t =
    _sb_student_t_ranef(ranef_correlated_draws_known_scale, :ranef_correlated_draws_known_scale)

ranef_correlated_draws_known_cor_student_t =
    _sb_student_t_ranef(ranef_correlated_draws_known_cor, :ranef_correlated_draws_known_cor)

# The emitted family of a known-value block, keyed by (known correlation?,
# Student-t?).
const _SB_KNOWN_RANEF_FAMILIES = Dict{Tuple{Bool,Bool},Tuple{Symbol,StanBlocks.SlicModel}}(
    (false, false) => (:ranef_correlated_draws_known_scale, ranef_correlated_draws_known_scale),
    (true, false) => (:ranef_correlated_draws_known_cor, ranef_correlated_draws_known_cor),
    (false, true) => (:ranef_correlated_draws_known_scale_student_t,
                      ranef_correlated_draws_known_scale_student_t),
    (true, true) => (:ranef_correlated_draws_known_cor_student_t,
                     ranef_correlated_draws_known_cor_student_t),
)

function _sb_level_correlated_ranef(base::StanBlocks.SlicModel, family::Symbol)
    family in _SB_LEVEL_CORRELATED_RANEF_BASES || error(
        "sbimpl: a level correlation (`gr(g; cor=...)`) is not implemented " *
        "for the `$family` random-effect emission")
    body = deepcopy(base.model)
    at = findfirst(s -> Meta.isexpr(s, :return), body.args)
    isnothing(at) && error("sbimpl: random-effect submodel `$family` has no `return`")
    body.args[at] = Expr(:return, :(L_level * $(only(body.args[at].args))))
    _sb_slic(body, base.data, base)
end

# Plain `(1 | g)` with a derived scale. Sibling of `ranef_intercept`, whose
# `log_scale ~ std_normal()` is exactly the sampled degree of freedom R2D2
# replaces.
ranef_intercept_r2d2 = StanBlocks.@slic begin
    xi ~ std_normal(; n=n_groups)
    return scale * xi[group_idx]
end

# Plain `(1 + x | g)` with a derived `tau`. Sibling of `ranef_correlated`.
ranef_correlated_r2d2 = StanBlocks.@slic begin
    L      ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    z_flat ~ std_normal(; n=n_terms * n_groups)
    z = to_matrix(z_flat, n_terms, n_groups)
    b = (diag_pre_multiply(tau, L) * z)'
    return rows_dot_product(Z, b[group_idx, :])
end

# Per-column empirical variance of the population design matrix. R2D2 weights
# each coefficient's share by `Var(x_k)` so the decomposition is a statement
# about explained VARIANCE rather than about raw coefficient magnitudes, which
# is what lets un-standardised and Bernoulli columns enter without the user
# pre-scaling anything (decision `kx8wkd`). Emitted from `X` rather than
# precomputed in Julia because the design columns are built as StanBlocks
# expressions -- categorical contrasts, `zscale`, splines -- not materialised
# vectors. When every column is data this lands in transformed data and is
# computed once.
StanBlocks.@deffun begin
    brm_col_variances(X::matrix[m, n], m::int, n::int)::vector[n] = begin
        rv = rep_vector(1., n)
        for k in 1:n
            rv[k] = variance(col(X, k))
        end
        rv
    end
end

# Assemble the population prior-scale vector for one R2D2-scoped predictor.
# `share_idx[j] == 0` means column `j` is NOT part of the decomposition -- the
# intercept always, plus any column carrying its own `effect(lp, coef) ~
# Normal(...)` override -- and keeps `fallback[j]`. Otherwise column `j` takes
# the Dirichlet share `phi[share_idx[j]]` of the explained variance:
#
#     scale[j] = sqrt(phi[share_idx[j]] * R2 * tau_bsv^2 / varx[j])
#
# One function rather than a broadcast expression so the decomposed and
# non-decomposed columns compose in a single pass with no index arithmetic at
# the call site.
StanBlocks.@deffun begin
    brm_r2d2_scale(share_idx::int[n], fallback::vector[n], varx::vector[n],
                   phi::vector[k], R2::real, tau_bsv::real,
                   n::int, k::int)::vector[n] = begin
        rv = rep_vector(0., n)
        for j in 1:n
            if share_idx[j] == 0
                rv[j] = fallback[j]
            else
                rv[j] = sqrt(phi[share_idx[j]] * R2 * tau_bsv^2 / varx[j])
            end
        end
        rv
    end
end

# Sample variance of each treatment-contrast dummy column of a categorical
# predictor, computed from its 1-based level index rather than from a
# materialised design matrix -- `_sb_cat` never builds one (it indexes
# `append_row(0., beta)[x]`). Level `l` in `2:n_levels` is the dummy
# `1(x == l)`, whose sample variance is `m * (n - m) / (n * (n - 1))` for `m`
# rows at that level -- exactly `variance(col(X, k))` had the dummy been a
# design column, so a contrast and a continuous column enter one R2D2
# simplex on the same explained-variance footing. Data-only, so it lands in
# transformed data.
StanBlocks.@deffun begin
    brm_member_effects(b::matrix[n_groups, n_terms], groups::int[n],
            members::int[n], columns::int[k])::vector[n] = begin
        rv = rep_vector(0.0, n)
        for i in 1:n
            rv[i] = b[groups[i], columns[members[i]]]
        end
        return rv
    end
    brm_cat_variances(x::int[n], n_levels::int, n::int)::vector[n_levels - 1] = begin
        rv = rep_vector(1., n_levels - 1)
        for l in 2:n_levels
            m = 0
            for i in 1:n
                if x[i] == l
                    m = m + 1
                end
            end
            rv[l - 1] = (m * (n - m)) / (n * (n - 1.))
        end
        rv
    end
end

# Multi-membership gathers. Membership indices and weights are row-major flat
# vectors: entries `(i-1)*n_memberships + m` describe observation `i`, member
# slot `m`. Keeping indices flat avoids relying on a Stan array-of-int matrix
# spelling while retaining a single validated preprocessing record in Julia.
StanBlocks.@deffun begin
    multi_membership_intercept(b::vector[n_groups],
                               group_idx::int[n_mm],
                               weights::vector[n_mm],
                               n_obs::int,
                               n_memberships::int)::vector[n_obs] = begin
        rv = rep_vector(0., n_obs)
        for i in 1:n_obs
            for m in 1:n_memberships
                j = (i - 1) * n_memberships + m
                rv[i] += weights[j] * b[group_idx[j]]
            end
        end
        rv
    end
    multi_membership_correlated(Z::matrix[n_obs, n_terms],
                                b::matrix[n_groups, n_terms],
                                group_idx::int[n_mm],
                                weights::vector[n_mm],
                                n_obs::int,
                                n_memberships::int)::vector[n_obs] = begin
        rv = rep_vector(0., n_obs)
        for i in 1:n_obs
            for m in 1:n_memberships
                j = (i - 1) * n_memberships + m
                for k in 1:n_terms
                    rv[i] += weights[j] * Z[i, k] * b[group_idx[j], k]
                end
            end
        end
        rv
    end
end

# `@stanonly` because `vector[m, n]` (an `array[m] vector[n]`) has no Julia
# emission; both helpers exist only to be called from the SLIC bodies below,
# so they are never invoked from Julia. `multi_normal_cholesky0` is the zero-mean
# array-vectorised MVN-Cholesky the typed-LHS `~` routes to (a distinctly-named
# `@lhs @lpxf` UDF, alongside the retained `multi_std_normal`/`multi_lkj...`
# typed-LHS helpers);
# `ranef_b_matrix` rebuilds the `n_groups × n_terms` matrix the public contract
# promises. The loop is why it is a `@deffun` -- Stan's `to_matrix` has no
# `array[] vector` overload, and `@slic` bodies cannot contain control flow.
StanBlocks.@deffun begin
    # Sized `_rng` companion FIRST: `@lpxf` registers the dispatch hooks, and
    # the companion names must already exist then. Without it a
    # likelihood-free program fails re-drawing centered group effects
    # ("`multi_normal_cholesky0` is missing `rng_expr`").
    multi_normal_cholesky0_rng(vector[m, n], scale::matrix[n, n])::vector[m, n] = begin
        rv::vector[m, n]
        for i in 1:m
            rv[i] = multi_normal_cholesky_rng(rep_vector(0., n), scale)
        end
        rv
    end
    @lhs @lpxf multi_normal_cholesky0_lpdf(x::vector[m, n], scale::matrix[n, n])::real = begin
        multi_normal_cholesky_lpdf(x, rep_vector(0., n), scale)
    end
    # The same law with row `i`'s Cholesky factor scaled by `s[i] > 0`: the
    # centered Student-t block, `x[i] ~ MVN(0, s[i]^2 * scale * scale')`. The
    # density is the unscaled one at `x[i] / s[i]` times `s[i]^-n`, so the
    # Cholesky log-determinant is still paid once, by one vectorised call.
    multi_normal_cholesky0_scaled_rng(vector[m, n], s::vector[m], scale::matrix[n, n])::vector[m, n] = begin
        rv::vector[m, n]
        for i in 1:m
            rv[i] = s[i] * multi_normal_cholesky_rng(rep_vector(0., n), scale)
        end
        rv
    end
    @lhs @lpxf multi_normal_cholesky0_scaled_lpdf(x::vector[m, n], s::vector[m], scale::matrix[n, n])::real = begin
        u::vector[m, n]
        for i in 1:m
            u[i] = x[i] / s[i]
        end
        multi_normal_cholesky0_lpdf(u, scale) - n * sum(log(s))
    end
    @stanonly ranef_b_matrix(b::vector[m, n])::matrix[m, n] = begin
        rv::matrix[m, n]
        for i in 1:m
            rv[i, :] = b[i]'
        end
        rv
    end
end

# Multinomial composition likelihood — a per-row K-category count response
# `obs::int[nrow, K]`. Two dispatch methods on `probs`: SHARED (one `vector[K]`
# simplex across all rows) delegates to StanBlocks' multi-row builtin; PER-ROW
# (`matrix[nrow, K]`, row i its own simplex — e.g. a scan carrier like the seal's
# per-year age composition) loops over rows. `Multinomial(N, probs)` routes here
# (`_sb_lik_family!(::Type{<:Multinomial})`); StanBlocks dispatches by the Stan type
# of `probs`. NOTE the `_rng` companions take a BARE type-TOKEN leading arg
# (`int[nrow, K]`, no name) as every sized `_rng` builtin does (multinomial_rng,
# builtin.jl) — a NAMED leading arg makes the auto-GQ `_gen` twin fail to type.
StanBlocks.@deffun begin
    @lhs @lpxf brm_multinomial_lpmf(obs::int[nrow, K], probs::matrix[nrow, K], N::int[nrow])::real = begin
        ll = 0.0
        for i in 1:nrow
            ll = ll + multinomial_lpmf(obs[i], to_vector(probs[i, :]), N[i])
        end
        ll
    end
    @lhs brm_multinomial_lpmf(obs::int[nrow, K], probs::vector[K], N::int[nrow])::real =
        multinomial_lpmf(obs, probs, N)
    # pointwise (per-row) log-likelihood twin for the `_likelihood` generated quantity.
    brm_multinomial_lpmfs(obs::int[nrow, K], probs::matrix[nrow, K], N::int[nrow])::vector[nrow] = begin
        lls::vector[nrow]
        for i in 1:nrow
            lls[i] = multinomial_lpmf(obs[i], to_vector(probs[i, :]), N[i])
        end
        lls
    end
    brm_multinomial_lpmfs(obs::int[nrow, K], probs::vector[K], N::int[nrow])::vector[nrow] = begin
        lls::vector[nrow]
        for i in 1:nrow
            lls[i] = multinomial_lpmf(obs[i], probs, N[i])
        end
        lls
    end
    # posterior-predictive (per-row) draw twin for the `_gen` generated quantity —
    # BARE type-token leading arg.
    brm_multinomial_rng(int[nrow, K], probs::matrix[nrow, K], N::int[nrow])::int[nrow, K] = begin
        rv::int[nrow, K]
        for i in 1:nrow
            rv[i, :] = multinomial_rng(to_vector(probs[i, :]), N[i])
        end
        rv
    end
    brm_multinomial_rng(int[nrow, K], probs::vector[K], N::int[nrow])::int[nrow, K] = begin
        rv::int[nrow, K]
        for i in 1:nrow
            rv[i, :] = multinomial_rng(probs, N[i])
        end
        rv
    end
end

ranef_intercept_centered = StanBlocks.@slic begin
    log_scale ~ std_normal()
    xi ~ normal(0., exp(log_scale); n=n_groups)
    return xi[group_idx]
end

ranef_correlated_centered = StanBlocks.@slic begin
    L   ~ lkj_corr_cholesky(1.; n=n_terms)
    tau ~ std_normal(; n=n_terms, lower=0.)
    b::vector[n_groups, n_terms] ~ multi_normal_cholesky0(diag_pre_multiply(tau, L))
    bm = ranef_b_matrix(b)   # n_groups x n_terms
    return rows_dot_product(Z, bm[group_idx, :])
end

# Centered sibling of `ranef_correlated_draws` for `(e | ID | g)` buckets.
ranef_correlated_draws_centered = StanBlocks.@slic begin
    L   ~ lkj_corr_cholesky(1.; n=n_terms)
    tau ~ std_normal(; n=n_terms, lower=0.)
    b::vector[n_groups, n_terms] ~ multi_normal_cholesky0(diag_pre_multiply(tau, L))
    return ranef_b_matrix(b)   # n_groups x n_terms
end

# Configured centered blocks use a plate of native MVN-Cholesky draws. With the
# heterogeneous custom `tau` density in the same submodel, the array-vector
# `multi_normal_cholesky0` tracetype cannot recover its free outer dimension;
# the plate carries that dimension explicitly and emits the model-scale effect
# parameter as `<binding>_b_cols_bc`. Keep prediction.jl's family table aligned.
ranef_correlated_draws_centered_generic = StanBlocks.@slic begin
    L ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    tau ~ std_normal(; n=n_terms, lower=0.0)
    b_cols ~ plate(; outer=(n_groups,)) do g
        bc::vector[n_terms] ~ multi_normal_cholesky(
            rep_vector(0., n_terms), diag_pre_multiply(tau, L))
        bc
    end
    return b_cols'
end

# The centered Student-t families (`_sb_student_t_ranef`, shapes
# `:centered_rows` / `:centered_plate`): the effect stays the parameter and each
# level's Cholesky factor is scaled by `sqrt(w[j])`.
ranef_correlated_draws_centered_student_t =
    _sb_student_t_ranef(ranef_correlated_draws_centered, :ranef_correlated_draws_centered)

ranef_correlated_draws_centered_generic_student_t =
    _sb_student_t_ranef(ranef_correlated_draws_centered_generic,
                        :ranef_correlated_draws_centered_generic)

# Centered siblings of the known-value families (`sd(...) = value`,
# `cor(:, ID) = R`): the effect itself is the parameter, under the block's
# covariance. `tau` -- and `L` for `_known_cor` -- arrive as caller kwargs
# exactly as in `ranef_correlated_draws_known_scale` / `_known_cor`, so the
# known part is data and the sampled part keeps its caller-level prior.
ranef_correlated_draws_centered_known_scale = StanBlocks.@slic begin
    L ~ lkj_corr_cholesky(lkj_eta; n=n_terms)
    b::vector[n_groups, n_terms] ~ multi_normal_cholesky0(diag_pre_multiply(tau, L))
    return ranef_b_matrix(b)   # n_groups x n_terms
end

ranef_correlated_draws_centered_known_cor = StanBlocks.@slic begin
    b::vector[n_groups, n_terms] ~ multi_normal_cholesky0(diag_pre_multiply(tau, L))
    return ranef_b_matrix(b)   # n_groups x n_terms
end

# The centered emission of a known-value block, keyed by whether its
# correlation is known. A known-value Student-t block has no centered emission
# (`_sb_refuse_centered_student_t`).
const _SB_KNOWN_CENTERED_RANEF_FAMILIES = Dict{Bool,Tuple{Symbol,StanBlocks.SlicModel}}(
    false => (:ranef_correlated_draws_centered_known_scale,
              ranef_correlated_draws_centered_known_scale),
    true => (:ranef_correlated_draws_centered_known_cor,
             ranef_correlated_draws_centered_known_cor),
)

sb_group_demo_slic = StanBlocks.@slic begin
    return group_block[group_idx, 1] + group_block[group_idx, 2]
end

sb_group_clamped_demo_slic = StanBlocks.@slic begin
    return group_block[group_idx, 1] + group_block[group_idx, 2]
end

# Zero-inflated Poisson. Per element:
#   y == 0 -> log_sum_exp(log(zi),  log1m(zi) + poisson_lpmf(0  | lambda))
#   y >  0 ->                       log1m(zi) + poisson_lpmf(y  | lambda)
# Defined here (not in StanBlocks/builtin.jl) so the BRM frontend can ship
# zero-inflated Poisson without an upstream addition; @deffun bodies are
# allowed control flow, which the per-element conditional needs. The
# `@lpxf` annotation on the first definition wires the SLIC sampling
# dispatch (lpxf_expr / rng_expr / likelihood_expr hooks) so
# `y ~ zero_inflated_poisson(lambda, zi)` resolves to the lpmf.
StanBlocks.@deffun begin
    @lpxf zero_inflated_poisson_lpmf(y::int, lambda::real, zi::real)::real = begin
        if y == 0
            log_sum_exp(log(zi), log1m(zi) + poisson_lpmf(0::int, lambda))
        else
            log1m(zi) + poisson_lpmf(y, lambda)
        end
    end
    zero_inflated_poisson_lpmf(y::int[n], lambda, zi)::real =
        sum(zero_inflated_poisson_lpmfs(y, lambda, zi))
    zero_inflated_poisson_lpmfs(y::int, lambda, zi)::real =
        zero_inflated_poisson_lpmf(y, lambda, zi)
    zero_inflated_poisson_lpmfs(y::int[n], lambda, zi)::vector[n] =
        jbroadcasted(zero_inflated_poisson_lpmf, y, lambda, zi)
    zero_inflated_poisson_rng(lambda::real, zi::real)::int = begin
        if bernoulli_rng(zi) == 1
            0
        else
            poisson_rng(lambda)
        end
    end
    zero_inflated_poisson_cell_rng(dummy, lambda, zi)::int =
        zero_inflated_poisson_rng(lambda, zi)
    zero_inflated_poisson_rng(int[n], lambda, zi)::int[n] =
        jbroadcasted(zero_inflated_poisson_cell_rng, rep_array(0, n), lambda, zi)
end

# One internal Stan family serves the public typed ordinal composition. The
# integer tags are emitted compile-time literals (structure: cumulative=1,
# stopping-ratio=2; link: logit=1, probit=2, cloglog=3). Keeping the tags inside
# one private UDF avoids a Cartesian product of public pair names while still
# giving StanBlocks the complete lpmf / pointwise-lpmf / RNG triad.
#
# For cumulative-logit the scalar density delegates to Stan's native
# ordered_logistic_lpmf after applying discrimination to both eta and the
# cutpoints. Cloglog uses its exact native CDF/log-CDF primitives. The probit log
# tails are StanBlocks' `normal_lcdf_stable` and `normal_lccdf_stable`: the
# gradient of Stan's own `normal_lcdf` is off by up to about 2e-5 (relative)
# from 1 to 40 standard deviations out, and its `normal_lccdf` is -inf beyond
# about 8.25. The stable forms match 256-bit values and gradients to 1e-12
# (test/ordinal_links.jl).
# Stopping-ratio has no native Stan distribution, so its sequential hazards are
# accumulated directly in log space.
StanBlocks.@deffun begin
    @stanonly brm_ordinal_logcdf(z::real, link::int)::real = begin
        if link == 1
            log_inv_logit(z)
        else
            if link == 2
                normal_lcdf_stable(z, 0., 1.)
            else
                log1m_exp(-exp(z))
            end
        end
    end
    @stanonly brm_ordinal_logccdf(z::real, link::int)::real = begin
        if link == 1
            log_inv_logit(-z)
        else
            if link == 2
                normal_lccdf_stable(z, 0., 1.)
            else
                -exp(z)
            end
        end
    end
    @stanonly brm_ordinal_cdf(z::real, link::int)::real = begin
        if link == 1
            inv_logit(z)
        else
            if link == 2
                Phi(z)
            else
                -expm1(-exp(z))
            end
        end
    end

    @stanonly @lpxf brm_ordinal_lpmf(y::int, eta::real, thresholds::vector[k],
                           discrimination::real, structure::int, link::int,
                           threshold_effect::vector[k])::real = begin
        K = k + 1
        if discrimination <= 0.
            negative_infinity()
        else
            if y < 1
                negative_infinity()
            else
                if y > K
                    negative_infinity()
                else
                    if structure == 1
                        if link == 1
                            ordered_logistic_lpmf(
                                y,
                                discrimination * eta,
                                discrimination .* thresholds,
                            )
                        else
                            if y == 1
                                z_first = discrimination * (thresholds[1] - eta)
                                brm_ordinal_logcdf(z_first, link)
                            else
                                if y == K
                                    z_last = discrimination * (thresholds[k] - eta)
                                    brm_ordinal_logccdf(z_last, link)
                                else
                                    z_hi = discrimination * (thresholds[y] - eta)
                                    z_lo = discrimination * (thresholds[y - 1] - eta)
                                    # Subtract the smaller tails, so a category
                                    # far below eta keeps its mass.
                                    lower_tail = brm_ordinal_logcdf(z_lo, link)
                                    if lower_tail > -0.6931471805599453
                                        log_diff_exp(
                                            brm_ordinal_logccdf(z_lo, link),
                                            brm_ordinal_logccdf(z_hi, link),
                                        )
                                    else
                                        log_diff_exp(
                                            brm_ordinal_logcdf(z_hi, link),
                                            lower_tail,
                                        )
                                    end
                                end
                            end
                        end
                    else
                        rv = 0.
                        for j in 1:k
                            z_stage = discrimination *
                                (thresholds[j] - eta - threshold_effect[j])
                            if j < y
                                rv += brm_ordinal_logccdf(z_stage, link)
                            else
                                if j == y
                                    rv += brm_ordinal_logcdf(z_stage, link)
                                end
                            end
                        end
                        rv
                    end
                end
            end
        end
    end

    # The threshold-effect matrix supplies n even with scalar predictors, so
    # values-free responses can infer their integer-vector predictive shape.
    @stanonly @lhs brm_ordinal_lpmf(y::int[n], eta::vector[n], thresholds::vector[k],
                     discrimination::vector[n], structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        rv = 0.
        for i in 1:n
            rv += brm_ordinal_lpmf(
                y[i], eta[i], thresholds, discrimination[i], structure, link,
                to_vector(threshold_effect[i, :]),
            )
        end
        rv
    end
    @stanonly @lhs brm_ordinal_lpmf(y::int[n], eta::vector[n], thresholds::vector[k],
                     discrimination::real, structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_lpmf(
            y, eta, thresholds, rep_vector(discrimination, n), structure, link,
            threshold_effect,
        )
    end
    @stanonly @lhs brm_ordinal_lpmf(y::int[n], eta::real, thresholds::vector[k],
                     discrimination::vector[n], structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_lpmf(
            y, rep_vector(eta, n), thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
    @stanonly @lhs brm_ordinal_lpmf(y::int[n], eta::real, thresholds::vector[k],
                     discrimination::real, structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_lpmf(
            y, rep_vector(eta, n), thresholds, rep_vector(discrimination, n),
            structure, link, threshold_effect,
        )
    end

    @stanonly brm_ordinal_lpmfs(args...) = begin
        brm_ordinal_lpmf(args...)
    end
    @stanonly brm_ordinal_lpmfs(y::int[n], eta::vector[n], thresholds::vector[k],
                      discrimination::vector[n], structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = brm_ordinal_lpmf(
                y[i], eta[i], thresholds, discrimination[i], structure, link,
                to_vector(threshold_effect[i, :]),
            )
        end
        rv
    end
    @stanonly brm_ordinal_lpmfs(y::int[n], eta::vector[n], thresholds::vector[k],
                      discrimination::real, structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_lpmfs(
            y, eta, thresholds, rep_vector(discrimination, n), structure, link,
            threshold_effect,
        )
    end
    @stanonly brm_ordinal_lpmfs(y::int[n], eta::real, thresholds::vector[k],
                      discrimination::vector[n], structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_lpmfs(
            y, rep_vector(eta, n), thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
    @stanonly brm_ordinal_lpmfs(y::int[n], eta::real, thresholds::vector[k],
                      discrimination::real, structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_lpmfs(
            y, rep_vector(eta, n), thresholds, rep_vector(discrimination, n),
            structure, link, threshold_effect,
        )
    end

    @stanonly brm_ordinal_rng(eta::real, thresholds::vector[k], discrimination::real,
                    structure::int, link::int,
                    threshold_effect::vector[k])::int = begin
        K = k + 1
        rv = K
        if structure == 1
            u = uniform_rng(0., 1.)
            for j in 1:k
                if rv == K
                    z_cumulative = discrimination * (thresholds[j] - eta)
                    if u <= brm_ordinal_cdf(z_cumulative, link)
                        rv += j - rv
                    end
                end
            end
        else
            for j in 1:k
                if rv == K
                    z_stopping = discrimination *
                        (thresholds[j] - eta - threshold_effect[j])
                    if bernoulli_rng(brm_ordinal_cdf(z_stopping, link)) == 1
                        rv += j - rv
                    end
                end
            end
        end
        rv
    end
    @stanonly brm_ordinal_rng(int[n], eta::vector[n], thresholds::vector[k],
                    discrimination::vector[n], structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        rv::int[n]
        for i in 1:n
            rv[i] = brm_ordinal_rng(
                eta[i], thresholds, discrimination[i], structure, link,
                to_vector(threshold_effect[i, :]),
            )
        end
        rv
    end
    @stanonly brm_ordinal_rng(int[n], eta::vector[n], thresholds::vector[k],
                    discrimination::real, structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], eta, thresholds, rep_vector(discrimination, n), structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_rng(int[n], eta::real, thresholds::vector[k],
                    discrimination::vector[n], structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], rep_vector(eta, n), thresholds, discrimination, structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_rng(int[n], eta::real, thresholds::vector[k],
                    discrimination::real, structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link, threshold_effect,
        )
    end

    # `y_min ~ coarsened(Ordinal(...); upper = y_max)`: the inclusive category
    # range `lo..hi` (1-based codes), `log P(lo <= Y <= hi)` in log space on the
    # smaller tail. Its predictive draw is the uncoarsened `brm_ordinal_rng`.
    @stanonly @lpxf brm_ordinal_range_lpmf(lo::int, hi::int, eta::real,
                           thresholds::vector[k], discrimination::real,
                           structure::int, link::int,
                           threshold_effect::vector[k])::real = begin
        K = k + 1
        if discrimination <= 0.
            negative_infinity()
        else
            if lo < 1
                negative_infinity()
            else
                if hi > K
                    negative_infinity()
                else
                    if lo > hi
                        negative_infinity()
                    else
                        if structure == 1
                            if lo == 1
                                if hi == K
                                    0.
                                else
                                    brm_ordinal_logcdf(
                                        discrimination * (thresholds[hi] - eta), link)
                                end
                            else
                                z_range_lo = discrimination * (thresholds[lo - 1] - eta)
                                if hi == K
                                    brm_ordinal_logccdf(z_range_lo, link)
                                else
                                    z_range_hi = discrimination * (thresholds[hi] - eta)
                                    range_lower_tail = brm_ordinal_logcdf(z_range_lo, link)
                                    if range_lower_tail > -0.6931471805599453
                                        log_diff_exp(
                                            brm_ordinal_logccdf(z_range_lo, link),
                                            brm_ordinal_logccdf(z_range_hi, link),
                                        )
                                    else
                                        log_diff_exp(
                                            brm_ordinal_logcdf(z_range_hi, link),
                                            range_lower_tail,
                                        )
                                    end
                                end
                            end
                        else
                            reached = 0.
                            for j in 1:(lo - 1)
                                reached += brm_ordinal_logccdf(
                                    discrimination *
                                    (thresholds[j] - eta - threshold_effect[j]), link)
                            end
                            if hi == K
                                reached
                            else
                                continued = 0.
                                for j in lo:hi
                                    continued += brm_ordinal_logccdf(
                                        discrimination *
                                        (thresholds[j] - eta - threshold_effect[j]), link)
                                end
                                reached + log1m_exp(continued)
                            end
                        end
                    end
                end
            end
        end
    end

    @stanonly brm_ordinal_range_lpmf(lo::int[n], hi::int[n], eta::vector[n],
                     thresholds::vector[k], discrimination::vector[n],
                     structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        rv = 0.
        for i in 1:n
            rv += brm_ordinal_range_lpmf(
                lo[i], hi[i], eta[i], thresholds, discrimination[i], structure,
                link, to_vector(threshold_effect[i, :]),
            )
        end
        rv
    end
    @stanonly brm_ordinal_range_lpmf(lo::int[n], hi::int[n], eta::vector[n],
                     thresholds::vector[k], discrimination::real,
                     structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_range_lpmf(
            lo, hi, eta, thresholds, rep_vector(discrimination, n), structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_lpmf(lo::int[n], hi::int[n], eta::real,
                     thresholds::vector[k], discrimination::vector[n],
                     structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_range_lpmf(
            lo, hi, rep_vector(eta, n), thresholds, discrimination, structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_lpmf(lo::int[n], hi::int[n], eta::real,
                     thresholds::vector[k], discrimination::real,
                     structure::int, link::int,
                     threshold_effect::matrix[n,k])::real = begin
        brm_ordinal_range_lpmf(
            lo, hi, rep_vector(eta, n), thresholds, rep_vector(discrimination, n),
            structure, link, threshold_effect,
        )
    end

    @stanonly brm_ordinal_range_lpmfs(args...) = begin
        brm_ordinal_range_lpmf(args...)
    end
    @stanonly brm_ordinal_range_lpmfs(lo::int[n], hi::int[n], eta::vector[n],
                      thresholds::vector[k], discrimination::vector[n],
                      structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = brm_ordinal_range_lpmf(
                lo[i], hi[i], eta[i], thresholds, discrimination[i], structure,
                link, to_vector(threshold_effect[i, :]),
            )
        end
        rv
    end
    @stanonly brm_ordinal_range_lpmfs(lo::int[n], hi::int[n], eta::vector[n],
                      thresholds::vector[k], discrimination::real,
                      structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_range_lpmfs(
            lo, hi, eta, thresholds, rep_vector(discrimination, n), structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_lpmfs(lo::int[n], hi::int[n], eta::real,
                      thresholds::vector[k], discrimination::vector[n],
                      structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_range_lpmfs(
            lo, hi, rep_vector(eta, n), thresholds, discrimination, structure,
            link, threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_lpmfs(lo::int[n], hi::int[n], eta::real,
                      thresholds::vector[k], discrimination::real,
                      structure::int, link::int,
                      threshold_effect::matrix[n,k])::vector[n] = begin
        brm_ordinal_range_lpmfs(
            lo, hi, rep_vector(eta, n), thresholds, rep_vector(discrimination, n),
            structure, link, threshold_effect,
        )
    end

    @stanonly brm_ordinal_range_rng(int[n], hi::int[n], eta::vector[n],
                    thresholds::vector[k], discrimination::vector[n],
                    structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], eta, thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_rng(int[n], hi::int[n], eta::vector[n],
                    thresholds::vector[k], discrimination::real,
                    structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], eta, thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_rng(int[n], hi::int[n], eta::real,
                    thresholds::vector[k], discrimination::vector[n],
                    structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], eta, thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
    @stanonly brm_ordinal_range_rng(int[n], hi::int[n], eta::real,
                    thresholds::vector[k], discrimination::real,
                    structure::int, link::int,
                    threshold_effect::matrix[n,k])::int[n] = begin
        brm_ordinal_rng(
            int[n], eta, thresholds, discrimination, structure, link,
            threshold_effect,
        )
    end
end

# `Ordinal(structure, link, eta, thresholds[, discrimination])` with thresholds
# the model gives (snag ordinal-varying-36cc2a82): a `@plate` cell's own vector,
# such as one examiner's ordered thresholds, or a declared vector at model
# scope. Unlike the implicit `ordered[k]` thresholds above, such a vector need
# not be increasing, so a cumulative one that is not strictly increasing gives
# the point log density -Inf, as RKPPL's guard does. The observed values are the
# category codes 1:(k + 1); a code outside them is a data error. The scalar
# density is `brm_ordinal_lpmf`'s, with no threshold effects.
StanBlocks.@deffun begin
    @stanonly brm_ordinal_explicit_ordered(thresholds::vector[k], structure::int)::int = begin
        bad = 0
        if structure == 1
            for j in 2:k
                if thresholds[j] <= thresholds[j - 1]
                    bad += 1
                end
            end
        end
        bad == 0
    end
    @stanonly brm_ordinal_explicit_code(y::int, k::int)::int = begin
        if y < 1
            reject("brm_ordinal_explicit: an observed category code is below 1; an Ordinal with explicit thresholds observes the codes 1:(length(thresholds) + 1)")
        else
            if y > k + 1
                reject("brm_ordinal_explicit: an observed category code exceeds length(thresholds) + 1; an Ordinal with explicit thresholds observes the codes 1:(length(thresholds) + 1)")
            end
        end
        y
    end
    @lhs @lpxf brm_ordinal_explicit_lpmf(y::int, eta::real, thresholds::vector[k],
                                         discrimination::real, structure::int,
                                         link::int)::real = begin
        if brm_ordinal_explicit_ordered(thresholds, structure) == 0
            negative_infinity()
        else
            brm_ordinal_lpmf(brm_ordinal_explicit_code(y, k), eta, thresholds,
                discrimination, structure, link, rep_vector(0., k))
        end
    end
    @lhs brm_ordinal_explicit_lpmf(y::int[n], eta::vector[n], thresholds::vector[k],
                                   discrimination::vector[n], structure::int,
                                   link::int)::real = begin
        rv = 0.
        if brm_ordinal_explicit_ordered(thresholds, structure) == 0
            rv += negative_infinity()
        else
            for i in 1:n
                rv += brm_ordinal_lpmf(brm_ordinal_explicit_code(y[i], k), eta[i],
                    thresholds, discrimination[i], structure, link, rep_vector(0., k))
            end
        end
        rv
    end
    @lhs brm_ordinal_explicit_lpmf(y::int[n], eta::vector[n], thresholds::vector[k],
                                   discrimination::real, structure::int,
                                   link::int)::real = begin
        brm_ordinal_explicit_lpmf(y, eta, thresholds, rep_vector(discrimination, n),
            structure, link)
    end
    @lhs brm_ordinal_explicit_lpmf(y::int[n], eta::real, thresholds::vector[k],
                                   discrimination::vector[n], structure::int,
                                   link::int)::real = begin
        brm_ordinal_explicit_lpmf(y, rep_vector(eta, n), thresholds, discrimination,
            structure, link)
    end
    # No `@lhs` here: its argument types equal the scalar observation's above.
    brm_ordinal_explicit_lpmf(y::int[n], eta::real, thresholds::vector[k],
                              discrimination::real, structure::int,
                              link::int)::real = begin
        brm_ordinal_explicit_lpmf(y, rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link)
    end

    brm_ordinal_explicit_lpmfs(y::int, eta::real, thresholds::vector[k],
                               discrimination::real, structure::int,
                               link::int)::real = begin
        brm_ordinal_explicit_lpmf(y, eta, thresholds, discrimination, structure, link)
    end
    brm_ordinal_explicit_lpmfs(y::int[n], eta::vector[n], thresholds::vector[k],
                               discrimination::vector[n], structure::int,
                               link::int)::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = brm_ordinal_explicit_lpmf(y[i], eta[i], thresholds,
                discrimination[i], structure, link)
        end
        rv
    end
    brm_ordinal_explicit_lpmfs(y::int[n], eta::vector[n], thresholds::vector[k],
                               discrimination::real, structure::int,
                               link::int)::vector[n] = begin
        brm_ordinal_explicit_lpmfs(y, eta, thresholds, rep_vector(discrimination, n),
            structure, link)
    end
    brm_ordinal_explicit_lpmfs(y::int[n], eta::real, thresholds::vector[k],
                               discrimination::vector[n], structure::int,
                               link::int)::vector[n] = begin
        brm_ordinal_explicit_lpmfs(y, rep_vector(eta, n), thresholds, discrimination,
            structure, link)
    end
    brm_ordinal_explicit_lpmfs(y::int[n], eta::real, thresholds::vector[k],
                               discrimination::real, structure::int,
                               link::int)::vector[n] = begin
        brm_ordinal_explicit_lpmfs(y, rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link)
    end

    # A forward draw (prior draws, predictions) from cumulative thresholds that
    # are not strictly increasing has no law to draw from: a fit gives such a
    # point -Inf, but a prior that does not order the vector can produce it.
    @stanonly brm_ordinal_explicit_check_draw(thresholds::vector[k], structure::int)::int = begin
        if brm_ordinal_explicit_ordered(thresholds, structure) == 0
            reject("brm_ordinal_explicit_rng: cumulative thresholds that are not strictly increasing have no categories to draw from; give the vector a prior that orders it, such as positive gaps")
        end
        1
    end
    brm_ordinal_explicit_rng(eta::real, thresholds::vector[k], discrimination::real,
                             structure::int, link::int)::int = begin
        checked = brm_ordinal_explicit_check_draw(thresholds, structure)
        brm_ordinal_rng(eta, thresholds, discrimination, structure, link,
            rep_vector(0., k))
    end
    brm_ordinal_explicit_rng(int[n], eta::vector[n], thresholds::vector[k],
                             discrimination::vector[n], structure::int,
                             link::int)::int[n] = begin
        checked = brm_ordinal_explicit_check_draw(thresholds, structure)
        rv::int[n]
        for i in 1:n
            rv[i] = brm_ordinal_rng(eta[i], thresholds, discrimination[i], structure,
                link, rep_vector(0., k))
        end
        rv
    end
    brm_ordinal_explicit_rng(int[n], eta::vector[n], thresholds::vector[k],
                             discrimination::real, structure::int,
                             link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], eta, thresholds,
            rep_vector(discrimination, n), structure, link)
    end
    brm_ordinal_explicit_rng(int[n], eta::real, thresholds::vector[k],
                             discrimination::vector[n], structure::int,
                             link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], rep_vector(eta, n), thresholds,
            discrimination, structure, link)
    end
    brm_ordinal_explicit_rng(int[n], eta::real, thresholds::vector[k],
                             discrimination::real, structure::int,
                             link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link)
    end
end

# `y_min ~ coarsened(Ordinal(structure, link, eta, thresholds[, d]); upper =
# y_max)` over thresholds the model gives (snag ordinal-explicit-149b4a5f): the
# inclusive range of category codes `lo..hi`, `log P(lo <= Y <= hi)`, from
# `brm_ordinal_range_lpmf` with no threshold effects. Both ends are codes
# 1:(k + 1), as the explicit form's response is; equal codes are an exact
# observation. A code outside them, or an upper code below its lower one, is a
# data error, checked on every row; a cumulative vector that is not strictly
# increasing gives -Inf, as `brm_ordinal_explicit` does. Predictive draws are
# single categories from the uncoarsened law.
StanBlocks.@deffun begin
    @stanonly brm_ordinal_explicit_range_codes(lo::int, hi::int, k::int)::int = begin
        checked_lo = brm_ordinal_explicit_code(lo, k)
        checked_hi = brm_ordinal_explicit_code(hi, k)
        if hi < lo
            reject("brm_ordinal_explicit_range: an upper category code is below its row's lower code; coarsened evidence over explicit thresholds observes codes lo <= hi in 1:(length(thresholds) + 1)")
        end
        1
    end
    @lhs @lpxf brm_ordinal_explicit_range_lpmf(lo::int, hi::int, eta::real,
                                               thresholds::vector[k],
                                               discrimination::real, structure::int,
                                               link::int)::real = begin
        checked = brm_ordinal_explicit_range_codes(lo, hi, k)
        if brm_ordinal_explicit_ordered(thresholds, structure) == 0
            negative_infinity()
        else
            brm_ordinal_range_lpmf(lo, hi, eta, thresholds, discrimination, structure,
                link, rep_vector(0., k))
        end
    end
    @lhs brm_ordinal_explicit_range_lpmf(lo::int[n], hi::int[n], eta::vector[n],
                                         thresholds::vector[k],
                                         discrimination::vector[n], structure::int,
                                         link::int)::real = begin
        rv = 0.
        for i in 1:n
            rv += brm_ordinal_explicit_range_lpmf(lo[i], hi[i], eta[i], thresholds,
                discrimination[i], structure, link)
        end
        rv
    end
    @lhs brm_ordinal_explicit_range_lpmf(lo::int[n], hi::int[n], eta::vector[n],
                                         thresholds::vector[k],
                                         discrimination::real, structure::int,
                                         link::int)::real = begin
        brm_ordinal_explicit_range_lpmf(lo, hi, eta, thresholds,
            rep_vector(discrimination, n), structure, link)
    end
    @lhs brm_ordinal_explicit_range_lpmf(lo::int[n], hi::int[n], eta::real,
                                         thresholds::vector[k],
                                         discrimination::vector[n], structure::int,
                                         link::int)::real = begin
        brm_ordinal_explicit_range_lpmf(lo, hi, rep_vector(eta, n), thresholds,
            discrimination, structure, link)
    end
    @lhs brm_ordinal_explicit_range_lpmf(lo::int[n], hi::int[n], eta::real,
                                         thresholds::vector[k],
                                         discrimination::real, structure::int,
                                         link::int)::real = begin
        brm_ordinal_explicit_range_lpmf(lo, hi, rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link)
    end

    brm_ordinal_explicit_range_lpmfs(lo::int, hi::int, eta::real,
                                     thresholds::vector[k], discrimination::real,
                                     structure::int, link::int)::real = begin
        brm_ordinal_explicit_range_lpmf(lo, hi, eta, thresholds, discrimination,
            structure, link)
    end
    brm_ordinal_explicit_range_lpmfs(lo::int[n], hi::int[n], eta::vector[n],
                                     thresholds::vector[k],
                                     discrimination::vector[n], structure::int,
                                     link::int)::vector[n] = begin
        rv::vector[n]
        for i in 1:n
            rv[i] = brm_ordinal_explicit_range_lpmf(lo[i], hi[i], eta[i], thresholds,
                discrimination[i], structure, link)
        end
        rv
    end
    brm_ordinal_explicit_range_lpmfs(lo::int[n], hi::int[n], eta::vector[n],
                                     thresholds::vector[k], discrimination::real,
                                     structure::int, link::int)::vector[n] = begin
        brm_ordinal_explicit_range_lpmfs(lo, hi, eta, thresholds,
            rep_vector(discrimination, n), structure, link)
    end
    brm_ordinal_explicit_range_lpmfs(lo::int[n], hi::int[n], eta::real,
                                     thresholds::vector[k],
                                     discrimination::vector[n], structure::int,
                                     link::int)::vector[n] = begin
        brm_ordinal_explicit_range_lpmfs(lo, hi, rep_vector(eta, n), thresholds,
            discrimination, structure, link)
    end
    brm_ordinal_explicit_range_lpmfs(lo::int[n], hi::int[n], eta::real,
                                     thresholds::vector[k], discrimination::real,
                                     structure::int, link::int)::vector[n] = begin
        brm_ordinal_explicit_range_lpmfs(lo, hi, rep_vector(eta, n), thresholds,
            rep_vector(discrimination, n), structure, link)
    end

    brm_ordinal_explicit_range_rng(hi::int, eta::real, thresholds::vector[k],
                                   discrimination::real, structure::int,
                                   link::int)::int = begin
        brm_ordinal_explicit_rng(eta, thresholds, discrimination, structure, link)
    end
    brm_ordinal_explicit_range_rng(int[n], hi::int[n], eta::vector[n],
                                   thresholds::vector[k], discrimination::vector[n],
                                   structure::int, link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], eta, thresholds, discrimination, structure,
            link)
    end
    brm_ordinal_explicit_range_rng(int[n], hi::int[n], eta::vector[n],
                                   thresholds::vector[k], discrimination::real,
                                   structure::int, link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], eta, thresholds, discrimination, structure,
            link)
    end
    brm_ordinal_explicit_range_rng(int[n], hi::int[n], eta::real,
                                   thresholds::vector[k], discrimination::vector[n],
                                   structure::int, link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], eta, thresholds, discrimination, structure,
            link)
    end
    brm_ordinal_explicit_range_rng(int[n], hi::int[n], eta::real,
                                   thresholds::vector[k], discrimination::real,
                                   structure::int, link::int)::int[n] = begin
        brm_ordinal_explicit_rng(int[n], eta, thresholds, discrimination, structure,
            link)
    end
end

# Hurdle-Poisson lpmf, pointwise log-pmf, and generated-quantities RNG.
# The positive component is a Poisson conditioned on Y > 0, so its log-pmf
# subtracts `poisson_lccdf(0 | lambda)`. Predictive draws use exact rejection
# sampling from that same zero-truncated component.
StanBlocks.@deffun begin
    @lpxf hurdle_poisson_lpmf(
        y::int, lambda::real, p_zero::real
    )::real = begin
        if y == 0
            log(p_zero)
        else
            log1m(p_zero) + poisson_lpmf(y, lambda) -
                (poisson_lccdf(0::int, lambda)::real)
        end
    end
    hurdle_poisson_lpmf(y::int[n], lambda, p_zero)::real =
        sum(hurdle_poisson_lpmfs(y, lambda, p_zero))
    hurdle_poisson_lpmfs(y::int, lambda, p_zero)::real =
        hurdle_poisson_lpmf(y, lambda, p_zero)
    hurdle_poisson_lpmfs(y::int[n], lambda, p_zero)::vector[n] =
        jbroadcasted(hurdle_poisson_lpmf, y, lambda, p_zero)

    hurdle_poisson_positive_rng(lambda::real)::int = begin
        draw::int[1]
        draw[1] = poisson_rng(lambda)
        while draw[1] == 0
            draw[1] = poisson_rng(lambda)
        end
        draw[1]
    end
    hurdle_poisson_rng(lambda::real, p_zero::real)::int = begin
        if bernoulli_rng(p_zero) == 1
            0
        else
            hurdle_poisson_positive_rng(lambda)
        end
    end
    hurdle_poisson_cell_rng(dummy, lambda, p_zero)::int =
        hurdle_poisson_rng(lambda, p_zero)
    hurdle_poisson_rng(int[n], lambda, p_zero)::int[n] =
        jbroadcasted(hurdle_poisson_cell_rng, rep_array(0, n), lambda, p_zero)
end

# Native-Stan von-Mises density with the two public BRM support contracts made
# explicit. `principal == 0` is Distributions.jl's `VonMises`: moving inclusive
# support `[mu - pi, mu + pi]`. `principal == 1` is `CircularVonMises`: fixed
# half-open support `[lo, hi)`, with `mu` and generated draws wrapped into it.
# The scalar density always delegates its in-support value to Stan's native
# `von_mises_lpdf`; the wrappers only add support/domain semantics.
StanBlocks.@deffun begin
    @lpxf brm_von_mises_lpdf(y::real, mu::real, kappa::real,
                             lo::real, hi::real, principal::int)::real = begin
        if kappa <= 0.
            negative_infinity()
        else
            if principal == 1
                if y < lo
                    negative_infinity()
                else
                    if y >= hi
                        negative_infinity()
                    else
                        wrapped_mu = lo + fmod(fmod(mu - lo, hi - lo) + hi - lo, hi - lo)
                        von_mises_lpdf(y, wrapped_mu, kappa)
                    end
                end
            else
                if y < mu - 3.141592653589793
                    negative_infinity()
                else
                    if y > mu + 3.141592653589793
                        negative_infinity()
                    else
                        von_mises_lpdf(y, mu, kappa)
                    end
                end
            end
        end
    end
    brm_von_mises_lpdf(y::vector[n], mu, kappa, lo::real, hi::real, principal::int)::real =
        sum(brm_von_mises_lpdfs(y, mu, kappa, lo, hi, principal))
    brm_von_mises_lpdfs(y::real, mu, kappa, lo::real, hi::real, principal::int)::real =
        brm_von_mises_lpdf(y, mu, kappa, lo, hi, principal)
    brm_von_mises_lpdfs(y::vector[n], mu, kappa, lo::real, hi::real, principal::int)::vector[n] =
        jbroadcasted(brm_von_mises_lpdf, y, mu, kappa, lo, hi, principal)

    brm_von_mises_rng(mu::real, kappa::real,
                      lo::real, hi::real, principal::int)::real = begin
        if kappa <= 0.
            reject("brm_von_mises_rng: kappa must be strictly positive")
            0.
        else
            draw = von_mises_rng(mu, kappa)
            if principal == 1
                lo + fmod(fmod(draw - lo, hi - lo) + hi - lo, hi - lo)
            else
                support_lo = mu - 3.141592653589793
                support_lo + fmod(fmod(draw - support_lo, 6.283185307179586) +
                                  6.283185307179586, 6.283185307179586)
            end
        end
    end
    brm_von_mises_cell_rng(dummy, mu, kappa, lo::real, hi::real, principal::int)::real =
        brm_von_mises_rng(mu, kappa, lo, hi, principal)
    brm_von_mises_rng(vector[n], mu, kappa, lo::real, hi::real, principal::int)::vector[n] =
        jbroadcasted(brm_von_mises_cell_rng, rep_vector(0., n), mu, kappa, lo, hi, principal)
end

# The family's own support (stanblocks-use §8, "A bound may read the family's
# arguments"), which its density and RNG honour: `[mu - pi, mu + pi]`, or
# `[lo, hi)` for the principal interval. StanBlocks declares it on a prior's
# parameter, a sampled `mu` included, and draws a prior-only value with
# `brm_von_mises_rng`; spelled as bounds instead, the draw was a truncated
# re-draw asking for an `_lccdf` companion the family does not have (todo
# 0w0ukqc). Needs StanBlocks 0.2.30 (snag autokwargs-suppo-412811f6). Scalar
# arguments only, as a prior's are; a per-row location keeps no declaration.
function StanBlocks.autokwargs(x::StanBlocks.CanonicalExpr{typeof(brm_von_mises),
        <:Tuple{Vararg{StanBlocks.StanExpr{<:Any,<:StanBlocks.StanType{<:Any,0}},5}}})
    mu, _, lo, hi, principal = x.args
    principal = StanBlocks.expr(principal)
    principal === 1 && return (; lower=lo, upper=hi)
    principal === 0 || return (;)
    (; lower=StanBlocks.stan_call(-, mu, pi), upper=StanBlocks.stan_call(+, mu, pi))
end

# Inverse-Gaussian (Wald) density with the BRM support contract made explicit.
# StanBlocks registers no `inverse_gaussian` builtin — neither the pinned
# 9a958f97 nor current 1ca694c — so, unlike `brm_von_mises` above, this triad
# cannot delegate to a native Stan density: it spells the closed form directly
# from long-registered builtins. The scalar density matches Distributions.jl's
# `logpdf(::InverseGaussian, x)` operation-for-operation:
# `(log(λ) - (log2π + 3*log(y)) - λ*(y-μ)^2/(μ^2*y))/2` on `y > 0` (else
# `-inf`), with `μ > 0`, `λ > 0` required. The `log2π` literal is
# `Float64(Distributions.log2π)` exactly. The RNG is the Michael–Schucane–Haas
# (1976) transform — the same algorithm Distributions.jl's
# `rand(::InverseGaussian)` uses — over `normal_rng` and `uniform_rng`.
StanBlocks.@deffun begin
    @lpxf brm_inverse_gaussian_lpdf(y::real, mu::real, lambda::real)::real = begin
        if mu <= 0.
            negative_infinity()
        else
            if lambda <= 0.
                negative_infinity()
            else
                if y <= 0.
                    negative_infinity()
                else
                    (log(lambda) - (1.8378770664093456 + 3. * log(y)) - lambda * (y - mu) * (y - mu) / (mu * mu * y)) / 2.
                end
            end
        end
    end
    brm_inverse_gaussian_lpdf(y::vector[n], mu, lambda)::real =
        sum(brm_inverse_gaussian_lpdfs(y, mu, lambda))
    brm_inverse_gaussian_lpdfs(y::real, mu, lambda)::real =
        brm_inverse_gaussian_lpdf(y, mu, lambda)
    brm_inverse_gaussian_lpdfs(y::vector[n], mu, lambda)::vector[n] =
        jbroadcasted(brm_inverse_gaussian_lpdf, y, mu, lambda)

    brm_inverse_gaussian_rng(mu::real, lambda::real)::real = begin
        if mu <= 0.
            reject("brm_inverse_gaussian_rng: mu must be strictly positive")
            0.
        else
            if lambda <= 0.
                reject("brm_inverse_gaussian_rng: lambda must be strictly positive")
                0.
            else
                # Michael–Schucane–Haas (1976): chi-square-via-normal
                # transform, then inversion with probability 1 - mu/(mu+x).
                z = normal_rng(0., 1.)
                v = z * z
                w = mu * v
                x = mu + mu / (2. * lambda) * (w - sqrt(w * (4. * lambda + w)))
                u = uniform_rng(0., 1.)
                if u < mu / (mu + x)
                    x
                else
                    mu * mu / x
                end
            end
        end
    end
    brm_inverse_gaussian_cell_rng(dummy, mu, lambda)::real =
        brm_inverse_gaussian_rng(mu, lambda)
    brm_inverse_gaussian_rng(vector[n], mu, lambda)::vector[n] =
        jbroadcasted(brm_inverse_gaussian_cell_rng, rep_vector(0., n), mu, lambda)
end

# The positive half-line is the family's own support (stanblocks-use §8): its
# density and RNG honour it. StanBlocks declares it on a prior's parameter and
# draws a prior-only value with `brm_inverse_gaussian_rng`; spelled as a bound
# instead, the draw was a truncated re-draw asking for an `_lccdf` companion
# the family does not have (todo 0w0ukqc).
StanBlocks.autokwargs(::StanBlocks.CanonicalExpr{typeof(brm_inverse_gaussian)}) =
    (; lower=0.0)

@eval StanBlocks.@deffun begin
    $((:(addprop(loc::vector[n], add::$add, prop::$prop)::vector[n] = begin
        sqrt($(_brm_addprop_variance(add_square)))
    end) for (add, add_square) in _BRM_ADDPROP_ADD_SCALES
        for prop in _BRM_ADDPROP_PROP_SCALES)...)
    # A grouped location takes per-location scales grouped the same way.
    @inline addprop(loc::RaggedVector, add::real, prop::real) = begin
        RaggedVector(addprop(loc.mem, add, prop), loc.ends)
    end
    @inline addprop(loc::RaggedVector, add::RaggedVector, prop::real) = begin
        RaggedVector(addprop(loc.mem, add.mem, prop), loc.ends)
    end
    @inline addprop(loc::RaggedVector, add::real, prop::RaggedVector) = begin
        RaggedVector(addprop(loc.mem, add, prop.mem), loc.ends)
    end
    @inline addprop(loc::RaggedVector, add::RaggedVector, prop::RaggedVector) = begin
        RaggedVector(addprop(loc.mem, add.mem, prop.mem), loc.ends)
    end
end

# Distinctly-named 2-arg `@lhs @lpxf` UDFs so typed-LHS sampling routes to a
# user-defined Stan function without clashing with Stan's scalar-only
# built-ins. `@lpxf` creates the base stub + `lpxf_expr` hook so
# `L ~ multi_lkj_corr_cholesky(1.)` resolves; `@lhs` registers the base
# tracetype so the 2-arg call dispatches to this lpdf with `m, n` bound from
# the declared LHS shape.
StanBlocks.@deffun begin
    @lhs @lpxf multi_lkj_corr_cholesky_lpdf(L::cholesky_factor_corr[m, n], x::real)::real = begin
        rv = 0.
        for i in 1:m
            rv += lkj_corr_cholesky_lpdf(L[i, :, :], x)::real
        end
        rv
    end
    @lhs @lpxf multi_std_normal_lpdf(x::vector[m, n])::real = begin
        rv = 0.
        for i in 1:m
            rv += std_normal_lpdf(x[i, :])::real
        end
        rv
    end
end

# `(expr | gr(g, by=b))` stratified random effects: independent LKJ-Cholesky +
# tau per level of `b`, so each stratum has its own full covariance structure.
# `stratum_idx[g]` maps each group-level to its stratum (walker pre-computes it
# and errors if any group straddles strata).
#   L   :: array[n_strata] cholesky_factor_corr[n_terms]
#   tau :: array[n_strata] vector<lower=0>[n_terms]
#   z   :: array[n_groups] vector[n_terms]
# Per-group contribution: b[g, :] = (diag_pre_multiply(tau[s], L[s]) * z[g])'
# where s = stratum_idx[g].
#
# The constrained hyperparameters and the per-group draws are separate plates.
# StanBlocks now natively collects a fixed constrained-matrix cell as
# `array[n_strata] cholesky_factor_corr[n_terms]` (StanBlocks `0421b28`), so
# this is no longer a flat typed-LHS workaround. The group plate takes the
# per-GROUP `stratum_idx` vector as its positional per-cell scalar (cell `g`
# reads element `g`): a whole-array gather of a constrained plate result
# still has no tracetype, while per-cell scalar indexing does. Do NOT gather
# it through `group_idx` here — `stratum_idx[group_idx]` is per-observation
# (length `n_obs`), and cell-indexing that into `n_groups` cells silently
# truncates to the first `n_groups` rows' strata. With `n_groups` sized from
# a cv-marked `group_idx`, only this group plate (z and b) re-draws in
# generated quantities; the stratum-level L/tau plates stay fitted.
ranef_correlated_by = StanBlocks.@slic begin
    L_s ~ plate(; outer=(n_strata,)) do s
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(1.)
        L
    end
    tau_s ~ plate(; outer=(n_strata,)) do s
        tau::vector[n_terms] ~ std_normal(; lower=0.)
        tau
    end
    b_T ~ plate(stratum_idx; outer=(n_groups,)) do sidx
        L_g = L_s[sidx]
        tau_g = tau_s[:, sidx]
        z_g::vector[n_terms] ~ std_normal()
        diag_pre_multiply(tau_g, L_g) * z_g
    end
    b = b_T'
    return rows_dot_product(Z, b[group_idx, :])
end

# Cross-formula stratified correlated ranef draws for brms-style
# `(e | ID | gr(g, by=b))` buckets. Matrix-returning variant of
# `ranef_correlated_by` so each sub-formula can slice its own column(s).
# Use the same three-plate spelling as `ranef_correlated_by`: constrained
# matrix cells stay stratum-level parameters, while the group plate is the
# cv-tainted surface. Return in the historical `n_groups x n_terms` layout.
ranef_correlated_by_draws = StanBlocks.@slic begin
    L_s ~ plate(; outer=(n_strata,)) do s
        L::cholesky_factor_corr[n_terms] ~ lkj_corr_cholesky(1.)
        L
    end
    tau_s ~ plate(; outer=(n_strata,)) do s
        tau::vector[n_terms] ~ std_normal(; lower=0.)
        tau
    end
    b_T ~ plate(stratum_idx; outer=(n_groups,)) do sidx
        L_g = L_s[sidx]
        tau_g = tau_s[:, sidx]
        z_g::vector[n_terms] ~ std_normal()
        diag_pre_multiply(tau_g, L_g) * z_g
    end
    return b_T'
end

# Treatment-coded categorical predictor. Allocates K-1 free betas; reference
# level 1 contributes 0.
# `x` is the per-row 1-based level index, `n_levels = K`.
_sb_cat = StanBlocks.@slic begin
    beta ~ std_normal(; n=n_levels - 1)
    return append_row(0., beta)[x]
end

# Treatment-coded categorical predictor with a caller-supplied Normal prior on
# the K-1 contrasts. Kept as a SIBLING of `_sb_cat` (exactly as `_popefs_normal`
# is of `popefs`) so configured and unconfigured blocks share one output shape.
# One shared `(location, scale)` covers every contrast; the reference level
# still contributes 0. The sampled parameter keeps the same `beta` name, so the
# Stan parameter is `cat_<lp>_<c>_beta` for both sibling submodels.
_sb_cat_normal = StanBlocks.@slic begin
    beta ~ normal(beta_loc, beta_scale; n=n_levels - 1)
    return append_row(0., beta)[x]
end

_sb_cat_generic = StanBlocks.@slic begin
    beta::vector[n_levels - 1]
    return append_row(0., beta)[x]
end

# `mod` is the SBBRMI caller's module: `_sb_cat_generic` is BRM-owned, so its
# `base.mod` cannot see consumer-defined custom families.
function _sb_cat_prior_model(prior::ExprColumn, n_contrasts::Int; mod::Module=@__MODULE__)
    _sb_vector_priors(_sb_cat_generic, :beta, fill(prior, n_contrasts); mod)
end

# Cell-mean coded categorical predictor (decision `0woa6hh`): the FIRST
# categorical term of a predictor with no intercept owns one coefficient per
# level and no reference, so every level can carry its own prior. Siblings of
# the three treatment-coded submodels above, same `beta` carrier and the same
# `cat_<lp>_<c>_beta` Stan parameter -- only its length (K, not K-1) and the
# absence of the pinned zero differ. `beta_loc` / `beta_scale` are per-level
# vectors here, exactly as `_popefs_normal`'s are per-column.
_sb_cat_cells = StanBlocks.@slic begin
    beta ~ std_normal(; n=n_levels)
    return beta[x]
end

_sb_cat_cells_normal = StanBlocks.@slic begin
    beta ~ normal(beta_loc, beta_scale; n=n_levels)
    return beta[x]
end

_sb_cat_cells_generic = StanBlocks.@slic begin
    beta::vector[n_levels]
    return beta[x]
end

# Minimal `ar(time, p=1)` autoregressive submodel. Adds an AR(1) noise process
# `u[t] = phi * u[t-1] + epsilon[t]` (with `u[1] = epsilon[1]`; no stationary
# init) to the linear predictor. `phi` is parameterized via `tanh(phi_raw)` so
# it stays in (-1, 1) under a `std_normal` prior on `phi_raw`. Rows are
# assumed to already be in time order; the `time` arg is used only as a
# length probe (explicit sort by time is a follow-up). Only `p=1` is
# supported for the first pass.
StanBlocks.@deffun begin
    ar1_recurse(phi::real, epsilon::vector[n], n::int)::vector[n] = begin
        u = rep_vector(0., n)
        u[1] = epsilon[1]
        for t in 2:n
            u[t] = phi * u[t-1] + epsilon[t]
        end
        u
    end
end

_sb_ar1 = StanBlocks.@slic begin
    n_obs = num_elements(time)
    phi_raw ~ std_normal()
    phi = tanh(phi_raw)
    epsilon ~ std_normal(; n=n_obs)
    return ar1_recurse(phi, epsilon, n_obs)
end

# Differenced AR(1) path. Starting at zero is load-bearing: `1 + dar(time)`
# leaves the formula intercept as the initial level instead of sampling a
# second, confounded location inside the term. The first difference has no
# inherited momentum (`d[0] = 0`), matching the CDC recurrence exactly.
StanBlocks.@deffun begin
    differenced_ar1_path(beta::real, sigma::real, z::vector[n])::vector[n + 1] = begin
        x = rep_vector(0., n + 1)
        increment = 0.
        if n > 0
            for t in 1:n
                increment = beta * increment + sigma * z[t]
                x[t + 1] = x[t] + increment
            end
        end
        x
    end
end

_sb_dar1 = StanBlocks.@slic begin
    n_innov = num_elements(time) - 1
    beta ~ normal(0.5, 0.2; lower=0., upper=1.)
    sigma ~ normal(0., 0.2; lower=0.)
    z ~ std_normal(; n=n_innov)
    return differenced_ar1_path(beta, sigma, z)
end

# Random-walk path: `dar` with the increments' persistence fixed at zero, so
# the trajectory is the zero-started cumulative sum of scaled innovations. The
# same zero start keeps the formula intercept as the initial level.
StanBlocks.@deffun begin
    random_walk_path(sigma::real, z::vector[n])::vector[n + 1] =
        append_row(0., sigma * cumulative_sum(z))
end

# Each row reads the walk at its own grid point, so a long frame whose rows share
# times (several groups per day) gets ONE shared walk — identical to the plain
# path when the times are unique.
StanBlocks.@deffun begin
    random_walk_rows(sigma::real, z::vector[n], idx::int[N])::vector[N] = begin
        x = random_walk_path(sigma, z)
        out::vector[N]
        for i in 1:N
            out[i] = x[idx[i]]
        end
        out
    end
end

# `z_new` holds the innovations of the steps a forecast appends past the fitted
# grid: none in a fit, and on a replay that appends steps `reprocess` marks
# their count `maybecv`, so StanBlocks draws them in generated quantities from
# their prior while `z` keeps the fit's coordinates.
_sb_rw1 = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    z ~ std_normal(; n=n_steps - 1)
    z_new ~ std_normal(; n=n_new_steps)
    return random_walk_rows(sigma, append_row(z, z_new), time_idx)
end

# `rw(time; order = 2)`: the zero-start second-order walk, `dar`'s path at
# persistence 1. The first increment is itself an innovation (`x[2] = sigma z[1]`)
# and every later one adds one (`x[t+1] - 2x[t] + x[t-1] = sigma z[t]`).
StanBlocks.@deffun begin
    random_walk2_rows(sigma::real, z::vector[n], idx::int[N])::vector[N] = begin
        x = differenced_ar1_path(1., sigma, z)
        out::vector[N]
        for i in 1:N
            out[i] = x[idx[i]]
        end
        out
    end
end

_sb_rw2 = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    z ~ std_normal(; n=n_steps - 1)
    z_new ~ std_normal(; n=n_new_steps)
    return random_walk2_rows(sigma, append_row(z, z_new), time_idx)
end

# `rw(time; order, sum_to_zero = true)`: the intrinsic walk of order 1 or 2 over
# its `n` points, standardized as `phi = x / sigma` (the scale stays outside the
# prior, as `car`'s). Its `order`-th differences are standard normal and `phi`'s
# sum carries `car`'s soft sum-to-zero, `Normal(0, 0.001 n)`. An order-2 walk's
# linear trend has no density at all; for it to be flat in the walk's own units
# (R-INLA's `rw2`, values' normalizer `sigma^-(n-2)`), not in `phi`'s, the density
# carries that direction's Jacobian, `log(sigma)`. Order 1 has no such direction.
# The `_rng` draws an order-1 walk exactly (a centred path is the hard-constrained
# law); an order-2 walk's prior is improper in its trend, so it has no prior draw.
StanBlocks.@deffun begin
    @lpxf brm_rw_sum_lpdf(phi::vector[n], sigma::real, order::int)::real = begin
        lp = normal_lpdf(sum(phi), 0., 0.001 * n)
        if order == 1
            lp += std_normal_lpdf(phi[2:n] - phi[1:(n - 1)])
        else
            lp += std_normal_lpdf(phi[3:n] - 2. * phi[2:(n - 1)] + phi[1:(n - 2)]) +
                log(sigma)
        end
        lp
    end
    # A joint law has no per-point decomposition: the whole density rides on
    # the first entry so the entries still sum to it.
    brm_rw_sum_lpdfs(phi::vector[n], sigma::real, order::int)::vector[n] = begin
        out = rep_vector(0., n)
        out[1] = brm_rw_sum_lpdf(phi, sigma, order)
        out
    end
    brm_rw_sum_rng(vector[n], sigma::real, order::int)::vector[n] = begin
        if order != 1
            reject("brm_rw_sum_rng: rw(time; order = 2, sum_to_zero = true) has an improper prior (a flat linear trend), so it has no prior draw")
        end
        path = rep_vector(0., n)
        for t in 2:n
            path[t] = path[t - 1] + normal_rng(0., 1.)
        end
        path - mean(path)
    end
    # Each row reads its point of `sigma * phi`; a forecast's appended points
    # continue the walk's recurrence from its last fitted ones with `z_new`.
    brm_rw_sum_rows(sigma::real, phi::vector[n], z_new::vector[m], order::int,
                    idx::int[N])::vector[N] = begin
        x = append_row(sigma * phi, rep_vector(0., m))
        for j in 1:m
            if order == 1
                x[n + j] = x[n + j - 1] + sigma * z_new[j]
            else
                x[n + j] = 2. * x[n + j - 1] - x[n + j - 2] + sigma * z_new[j]
            end
        end
        out::vector[N]
        for i in 1:N
            out[i] = x[idx[i]]
        end
        out
    end
end

_sb_rw_sum = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    phi::vector[n_steps] ~ brm_rw_sum(sigma, order)
    z_new ~ std_normal(; n=n_new_steps)
    return brm_rw_sum_rows(sigma, phi, z_new, order, time_idx)
end

# D takes second differences. If AA' = DD' and CC' = A'A + sigma² I,
# r = A(C' \ z) transforms the packed curvature to standardized differences.
# This whitens the prior plus unit curvature in physical field values. The
# actual prior scores r and includes log|A| - log|C| for the change of measure.
# `brm_rw2_factors`, `brm_rw2_transform` and `brm_rw2_basis_path` already
# exist as Julia functions (rw2_walk.jl, which the RK backend calls), so the
# definitions below add only their Stan form.
StanBlocks.@deffun begin
    brm_rw2_factors(sigma::real, m::int)::matrix[m, 6] = begin
        # Columns 1:3 and 4:6 store the diagonal and first two subdiagonals
        # of each lower triangular factor, indexed by row. A is known exactly.
        bands = rep_matrix(0., m, 6)
        for i in 1:m
            denom = (1. * i) * (i + 1.)
            bands[i, 1] = sqrt((i + 2.) * (i + 3.) / denom)
            if i > 1
                bands[i, 2] = -2. * sqrt((i - 1.) * (i + 2.) / denom)
            end
            if i > 2
                bands[i, 3] = 1. / bands[i - 2, 1]
            end
        end
        # QR of [A; sigma*I] gives C' directly. Insert rows in order of
        # their first nonzero and carry a 2-by-2 upper triangle to the next
        # column. Orthogonal rotations avoid subtracting nearly equal squares
        # in the final pivots of a long walk with a small innovation scale.
        carry_diag = bands[1, 1]
        carry_off = 0.
        carry_next = 0.
        if m > 1
            carry_diag = hypot(bands[1, 1], bands[2, 2])
            carry_off = (bands[2, 2] / carry_diag) * bands[2, 1]
            carry_next = (bands[1, 1] / carry_diag) * bands[2, 1]
        end
        for i in 1:m
            pivot = hypot(carry_diag, sigma)
            bands[i, 4] = pivot
            if i < m
                super1 = (carry_diag / pivot) * carry_off
                next_diag = hypot(carry_next, (sigma / pivot) * carry_off)
                if i + 1 < m
                    # The new row of A spans columns i through i+2.
                    pivot2 = hypot(pivot, bands[i + 2, 3])
                    cosine = pivot / pivot2
                    sine = bands[i + 2, 3] / pivot2
                    bands[i, 4] = pivot2
                    bands[i + 1, 5] = cosine * super1 + sine * bands[i + 2, 2]
                    bands[i + 2, 6] = sine * bands[i + 2, 1]
                    rem1 = cosine * bands[i + 2, 2] - sine * super1
                    rem2 = cosine * bands[i + 2, 1]
                    carry_diag = hypot(next_diag, rem1)
                    carry_off = (rem1 / carry_diag) * rem2
                    carry_next = (next_diag / carry_diag) * rem2
                else
                    bands[i + 1, 5] = super1
                    carry_diag = next_diag
                end
            end
        end
        bands
    end
    brm_rw2_transform(sigma::real, basis::vector[n])::vector[n + 1] = begin
        m = n - 2
        bands = brm_rw2_factors(sigma, m)
        work = rep_vector(0., m)
        out = rep_vector(0., n + 1)
        out[1] = basis[1]
        out[2] = basis[2]
        for k in 1:m
            i = m + 1 - k
            rhs = basis[i + 2]
            if i < m
                rhs -= bands[i + 1, 5] * work[i + 1]
            end
            if i + 1 < m
                rhs -= bands[i + 2, 6] * work[i + 2]
            end
            work[i] = rhs / bands[i, 4]
        end
        for i in 1:m
            r = bands[i, 1] * work[i]
            if i > 1
                r += bands[i, 2] * work[i - 1]
            end
            if i > 2
                r += bands[i, 3] * work[i - 2]
            end
            out[i + 2] = r
            out[n + 1] += log(bands[i, 1]) - log(bands[i, 4])
        end
        out
    end
    @lpxf brm_rw2_basis_lpdf(basis::vector[n], sigma::real)::real = begin
        parts = brm_rw2_transform(sigma, basis)
        std_normal_lpdf(basis[1]) + std_normal_lpdf(parts[3:n]) + parts[n + 1] - log(1.0 * n)
    end
    brm_rw2_basis_lpdfs(basis::vector[n], sigma::real)::vector[n] = begin
        out = rep_vector(0., n)
        out[1] = brm_rw2_basis_lpdf(basis, sigma)
        out
    end
    brm_rw2_basis_rng(vector[n], sigma::real)::vector[n] = begin
        reject("brm_rw2_basis_rng: an intrinsic second-order walk has a flat linear trend and no prior draw")
        rep_vector(0., n)
    end
    brm_rw2_basis_path(sigma::real, basis::vector[n])::vector[n] = begin
        x = rep_vector(0., n)
        increment = 0.
        for t in 3:n
            increment += basis[t]
            x[t] = x[t - 1] + increment
        end
        level = sum(x) / n
        moment = 0.
        mid = (n + 1.) / 2.
        for t in 1:n
            moment += (t - mid) * x[t]
        end
        slope = 12. * moment / (n * (n - 1.) * (n + 1.))
        for t in 1:n
            x[t] = sigma * ((x[t] - level) - (t - mid) * slope + 0.001 * basis[1]) +
                (t - mid) * basis[2]
        end
        x
    end
    brm_rw2_basis_rows(sigma::real, basis::vector[n], z_new::vector[m],
                       idx::int[N])::vector[N] = begin
        parts = brm_rw2_transform(sigma, basis)
        x = append_row(brm_rw2_basis_path(sigma, parts[1:n]), rep_vector(0., m))
        for j in 1:m
            x[n + j] = 2. * x[n + j - 1] - x[n + j - 2] + sigma * z_new[j]
        end
        out::vector[N]
        for i in 1:N
            out[i] = x[idx[i]]
        end
        out
    end
end

_sb_rw2_sum = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    basis::vector[n_steps] ~ brm_rw2_basis(sigma)
    z_new ~ std_normal(; n=n_new_steps)
    return brm_rw2_basis_rows(sigma, basis, z_new, time_idx)
end

# Grouped correlated damped walk: per-group deviations over W steps whose
# innovations are correlated across the P groups by the Cholesky factor `L`
# (data, from the term's `cor=`), damped by `rho` with the stationary scaling
# `sigma * sqrt(1 - rho^2)`; each row reads the deviation of its own group at
# its own step. `eta` is column-major `P × W`.
# The Q levels a replay redraws (`resample_groups` naming the `by` column) follow
# the fitted ones, rows `P + 1:P + Q`: their innovations are those of the fitted
# levels mapped by `A` plus `Lc` times their own `eta_lev` (column-major `Q × W`),
# the conditional law given the fitted levels the replay keeps. A fit has Q = 0.
# Independent levels (no `cor=`, or `cor=I`) read `eta` and `eta_lev` as they are,
# with no factor, so a walk costs `O((P + Q) W)`: `independent_damped_walk`.
# Both run the one recurrence, `brm_damped_walk_cells`, on the `(P + Q) × W`
# innovations `U`.
StanBlocks.@deffun begin
    brm_damped_walk_cells(sigma::real, rho::real, U::matrix[R, W],
                          group_idx::int[N], step_idx::int[N])::vector[N] = begin
        delta::matrix[R, W]
        prev = sigma * col(U, 1)
        delta[:, 1] = prev
        scale = sigma * sqrt(1.0 - rho * rho)
        for w in 2:W
            prev = rho * prev + scale * col(U, w)
            delta[:, w] = prev
        end
        out::vector[N]
        for i in 1:N
            out[i] = delta[group_idx[i], step_idx[i]]
        end
        out
    end
    correlated_damped_walk(sigma::real, rho::real, eta::vector[PW], eta_lev::vector[QW],
                           L::matrix[P, P], A::matrix[Q, P], Lc::matrix[Q, Q], W::int,
                           group_idx::int[N], step_idx::int[N])::vector[N] = begin
        V = L * to_matrix(eta, P, W)
        brm_damped_walk_cells(sigma, rho, append_row(V, A * V + Lc * to_matrix(eta_lev, Q, W)),
                              group_idx, step_idx)
    end
    independent_damped_walk(sigma::real, rho::real, eta::vector[PW], eta_lev::vector[QW],
                            P::int, Q::int, W::int,
                            group_idx::int[N], step_idx::int[N])::vector[N] =
        brm_damped_walk_cells(sigma, rho,
                              append_row(to_matrix(eta, P, W), to_matrix(eta_lev, Q, W)),
                              group_idx, step_idx)
end

# `eta_new` are the appended steps' innovations, as `z_new` of `_sb_rw1`; the
# column-major layout puts them after the fitted steps' `eta`. `eta_lev` are the
# innovations of the levels a replay redraws, over every step: none in a fit, and
# on a resample replay `reprocess` marks their count `maybecv`, so StanBlocks
# draws them in generated quantities while `eta` keeps the fit's coordinates.
_sb_cdar = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    rho ~ normal(0.5, 0.2; lower=0., upper=1.)
    eta ~ std_normal(; n=n_groups * n_steps)
    eta_new ~ std_normal(; n=n_groups * n_new_steps)
    eta_lev ~ std_normal(; n=n_new_groups * (n_steps + n_new_steps))
    return correlated_damped_walk(sigma, rho, append_row(eta, eta_new), eta_lev, L, A_new,
                                  L_new, n_steps + n_new_steps, group_idx, step_idx)
end

# `_sb_cdar` with independent levels: the same parameters and the same law as
# `_sb_cdar` with `L = I`, `A_new = 0` and `L_new = I`, none of which is data.
_sb_cdar_iid = StanBlocks.@slic begin
    sigma ~ normal(0., 0.2; lower=0.)
    rho ~ normal(0.5, 0.2; lower=0., upper=1.)
    eta ~ std_normal(; n=n_groups * n_steps)
    eta_new ~ std_normal(; n=n_groups * n_new_steps)
    eta_lev ~ std_normal(; n=n_new_groups * (n_steps + n_new_steps))
    return independent_damped_walk(sigma, rho, append_row(eta, eta_new), eta_lev, n_groups,
                                   n_new_groups, n_steps + n_new_steps, group_idx, step_idx)
end

# Areal `car(area; edges=..., type=...)`. `phi` lives on the STRUCTURED nodes
# only (areas with at least one neighbour), ordered so that every connected
# component is one contiguous segment `comp_start[c] .+ (0:comp_size[c]-1)`; the
# edges index that ordering. The ICAR density is the pairwise-difference
# kernel plus a soft sum-to-zero per component (Morris et al. 2019). The `_rng`
# draws the same law exactly, with a hard per-component constraint: with
# `M = Q + sum_c 1_c 1_c' / n_c` (positive definite), `y ~ N(0, inv(M))`
# centred within each component has covariance `pinv(Q)`.
StanBlocks.@deffun begin
    brm_icar_rng(vector[n], node1::int[E], node2::int[E], comp_start::int[C],
                 comp_size::int[C])::vector[n] = begin
        M = rep_matrix(0., n, n)
        for e in 1:E
            M[node1[e], node1[e]] += 1.
            M[node2[e], node2[e]] += 1.
            M[node1[e], node2[e]] -= 1.
            M[node2[e], node1[e]] -= 1.
        end
        for c in 1:C
            for a in comp_start[c]:(comp_start[c] + comp_size[c] - 1)
                for b in comp_start[c]:(comp_start[c] + comp_size[c] - 1)
                    M[a, b] += 1. / comp_size[c]
                end
            end
        end
        y = multi_normal_rng(rep_vector(0., n), inverse_spd(M))
        for c in 1:C
            centre = mean(segment(y, comp_start[c], comp_size[c]))
            for a in comp_start[c]:(comp_start[c] + comp_size[c] - 1)
                y[a] -= centre
            end
        end
        y
    end
    @lpxf brm_icar_lpdf(phi::vector[n], node1::int[E], node2::int[E], comp_start::int[C],
                        comp_size::int[C])::real = begin
        lp = -0.5 * dot_self(phi[node1] - phi[node2])
        for c in 1:C
            lp += normal_lpdf(sum(segment(phi, comp_start[c], comp_size[c])), 0., 0.001 * comp_size[c])
        end
        lp
    end
    # A joint law has no per-node decomposition: the whole density rides on
    # the first entry so the entries still sum to it.
    brm_icar_lpdfs(phi::vector[n], node1::int[E], node2::int[E], comp_start::int[C],
                   comp_size::int[C])::vector[n] = begin
        out = rep_vector(0., n)
        out[1] = brm_icar_lpdf(phi, node1, node2, comp_start, comp_size)
        out
    end
end

# Per-area effects: `struct_idx[k]` is area `k`'s position in `phi` (0 for an
# island); `inv_scale[k]` is `1 / s_c` of its component (0 for an island), so an
# island's BYM2 effect is `sigma * theta[k]`.
StanBlocks.@deffun begin
    car_icar_effects(sigma::real, phi::vector[n], struct_idx::int[N])::vector[N] = begin
        out = rep_vector(0., N)
        for k in 1:N
            if struct_idx[k] > 0
                out[k] = sigma * phi[struct_idx[k]]
            end
        end
        out
    end
    car_bym2_effects(sigma::real, rho::real, phi::vector[n], theta::vector[N],
                     struct_idx::int[N], inv_scale::vector[N])::vector[N] = begin
        out::vector[N]
        for k in 1:N
            out[k] = sqrt(1. - rho * (struct_idx[k] > 0)) * theta[k]
            if struct_idx[k] > 0
                out[k] += sqrt(rho * inv_scale[k]) * phi[struct_idx[k]]
            end
        end
        sigma * out
    end
    # The variance-scaled ICAR field (`scaled=true`): BYM2 with its mixing share
    # held at 1, so an island `k` reads its own `theta[island_idx[k]]`.
    car_icar_scaled_effects(sigma::real, phi::vector[n], theta::vector[I],
                            struct_idx::int[N], island_idx::int[N],
                            inv_scale::vector[N])::vector[N] = begin
        out::vector[N]
        for k in 1:N
            if struct_idx[k] > 0
                out[k] = sqrt(inv_scale[k]) * phi[struct_idx[k]]
            else
                out[k] = theta[island_idx[k]]
            end
        end
        sigma * out
    end
    car_rows(effects::vector[N], row_idx::int[R])::vector[R] = effects[row_idx]
end

_sb_car_icar = StanBlocks.@slic begin
    sigma ~ normal(0., 1.; lower=0.)
    phi::vector[n_struct] ~ brm_icar(node1, node2, comp_start, comp_size)
    effects = car_icar_effects(sigma, phi, struct_idx)
    return car_rows(effects, row_idx)
end

_sb_car_bym2 = StanBlocks.@slic begin
    sigma ~ normal(0., 1.; lower=0.)
    rho ~ beta(0.5, 0.5; lower=0., upper=1.)
    phi::vector[n_struct] ~ brm_icar(node1, node2, comp_start, comp_size)
    theta ~ std_normal(; n=n_nodes)
    effects = car_bym2_effects(sigma, rho, phi, theta, struct_idx, inv_scale)
    return car_rows(effects, row_idx)
end

_sb_car_icar_scaled = StanBlocks.@slic begin
    sigma ~ normal(0., 1.; lower=0.)
    phi::vector[n_struct] ~ brm_icar(node1, node2, comp_start, comp_size)
    theta ~ std_normal(; n=n_island)
    effects = car_icar_scaled_effects(sigma, phi, theta, struct_idx, island_idx, inv_scale)
    return car_rows(effects, row_idx)
end

# Penalized 1-D thin-plate regression spline. `Xnull` is the unpenalized
# centered linear column: the formula intercept owns the null space's
# constant, so `1 + s(x) + s(z)` stays identified. `Zpen` is the range-space
# basis after the wiggliness penalty has been diagonalized and absorbed into
# the columns. The standardized range coefficients therefore have one iid
# Gaussian scale, matching the mixed-model parameterization used by mgcv/brms.
# The caller adds the resulting length-N contribution directly to the linear
# predictor.
#
# That scale is `sd_pen[1]` rather than a bare `sds` so `sd(<lp|:>, s(x)) ~
# Exponential(scale)` configures THIS submodel instead of selecting a second
# copy of it: the configured semantic prior replaces the default
# half-standard-normal the formula gets when it says nothing. Only the scale is
# configurable — `b_pen_raw` stays standardized, because scaling it would
# duplicate the smoothing SD and change the advertised parameterization
# (decision `145tp0o`).
_sb_s_generic = StanBlocks.@slic begin
    n_pen = dims(Zpen)[2]
    b_fixed::vector[1]
    sd_pen ~ std_normal(; n=1, lower=0.0)
    b_pen_raw ~ std_normal(; n=n_pen)
    b_pen = sd_pen[1] * b_pen_raw
    return Xnull * b_fixed + Zpen * b_pen
end

# Two-margin tensor-product smooth. With cubic-regression-spline margins each
# null space has dimension two. Removing the tensor intercept leaves three
# unpenalized NN columns. The remaining RR, RN, and NR blocks correspond to the
# three penalties used by mgcv/brms `t2(..., full=FALSE)` and deliberately get
# distinct smoothing scales.
#
# The three scales are one `vector[3]` in fixed (rr, rn, nr) order so a per-block
# `sd(<lp|:>, t2(x, z), <block>)` statement can configure any subset of them
# through their semantic prior expressions, leaving the rest half-standard-normal.
# `_SB_T2_BLOCKS` owns the component -> index order.
_sb_t2_generic = StanBlocks.@slic begin
    n_rr = dims(Zrr)[2]
    n_rn = dims(Zrn)[2]
    n_nr = dims(Znr)[2]
    b_fixed::vector[3]
    sd_pen ~ std_normal(; n=3, lower=0.0)
    b_rr_raw ~ std_normal(; n=n_rr)
    b_rn_raw ~ std_normal(; n=n_rn)
    b_nr_raw ~ std_normal(; n=n_nr)
    b_rr = sd_pen[1] * b_rr_raw
    b_rn = sd_pen[2] * b_rn_raw
    b_nr = sd_pen[3] * b_nr_raw
    return Xfixed * b_fixed + Zrr * b_rr + Zrn * b_rn + Znr * b_nr
end

# brms-style `me(x_obs, sd_x)` measurement-error predictor. The submodel
# allocates a length-N latent `x_true` vector with prior `std_normal` and
# emits the observation likelihood `x_obs ~ normal(x_true, sd_x)` directly.
# (Earlier StanBlocks versions silently dropped data-LHS `~` inside submodel
# bodies; that's fixed, so we keep the likelihood self-contained.)
# The linear predictor uses `x_true` via popefs's free beta, so `me` behaves
# like a regular continuous covariate except the predictor values themselves
# are parameters.
# `x_true` is a genuine model-scale quantity — the latent TRUE covariate, on
# the same scale as the observed one — so unlike a standardized innovation it
# takes a prior directly, via `latent(<lp|:>, me(x)) ~ Normal(loc, scale)`.
# Location/scale are data, defaulting to (0, 1): the standard normal the
# inline form had. The observation likelihood is never configurable.
_sb_me = StanBlocks.@slic begin
    x_true ~ normal(x_true_loc, x_true_scale; n=num_elements(x_obs))
    x_obs ~ normal(x_true, sd_x)
    return x_true
end

# BLOQ predictor. Quantified rows stay data; `x == lloq` rows allocate only the
# unknown coordinates, give them the term's Normal prior truncated to
# their row-wise bounds, then scatter exact and latent values back onto the
# formula's row axis. This is evidence about the predictor itself, not a
# response-likelihood wrapper and not an LLOQ/2 substitution.
_sb_interval_censored_predictor = StanBlocks.@slic begin
    n_interval = num_elements(Jinterval)
    x_interval :: vector[n_interval] ~ truncated(
        normal, x_true_loc, x_true_scale; lower=x_lower, upper=x_upper)
    return mi_merge(x_exact, x_interval, Jexact, Jinterval,
                    num_elements(Jexact) + n_interval)
end

# Carvalho-Polson-Scott horseshoe prior, scalar form. Standard
# reparameterisation: beta = raw * lambda * tau with raw ~ N(0,1) and
# half-Cauchy(0,1) local + global scales. Each `coef ~ Horseshoe()`
# call site gets its own (raw, lambda, tau) triple via SLIC's per-call
# scoping.
_sb_horseshoe = StanBlocks.@slic begin
    raw    ~ std_normal()
    lambda ~ cauchy(0., 1.; lower=0.)
    tau    ~ cauchy(0., 1.; lower=0.)
    return raw * lambda * tau
end

# Configured sibling. The no-keyword formula path deliberately keeps calling
# `_sb_horseshoe`, so an unconfigured model retains its historical SLIC body
# and emitted Stan byte for byte. The raw draw stays standardized: changing it
# would duplicate the local/global scales and alter the advertised hierarchy.
_sb_horseshoe_scaled = StanBlocks.@slic begin
    raw    ~ std_normal()
    lambda ~ cauchy(0., local_scale; lower=0.)
    tau    ~ cauchy(0., global_scale; lower=0.)
    return raw * lambda * tau
end

# One of several Horseshoe coefficients of a predictor: its own draw and local
# scale, over the global scale `tau` the predictor's coefficients share.
_sb_horseshoe_column = StanBlocks.@slic begin
    raw    ~ std_normal()
    lambda ~ cauchy(0., local_scale; lower=0.)
    return raw * lambda * tau
end

# Missing-data scatter. Builds a length-`n` vector by placing the observed
# values at positions `Jobs` and the imputed parameters at positions `Jmis`.
# Mutation is allowed inside `@deffun` bodies (top-level @slic blocks are
# single-assignment), which is why the merge lives here rather than inline.
StanBlocks.@deffun begin
    mi_merge(y_obs::vector[n_obs], y_mis::vector[n_mis],
             Jobs::int[n_obs], Jmis::int[n_mis], n::int)::vector[n] = begin
        rv = rep_vector(0., n)
        if n_obs > 0
            for i in 1:n_obs; rv[Jobs[i]] = y_obs[i]; end
        end
        if n_mis > 0
            for i in 1:n_mis; rv[Jmis[i]] = y_mis[i]; end
        end
        return rv
    end
end

# The response split is independent of the distribution. Its sampling calls
# are replaced at construction with the lowered RHS; shape-aware `maybe_index`
# then slices each argument while leaving scalar parameters unchanged.
_sb_mi_response = StanBlocks.@slic begin
    n_mis = num_elements(Jmis)
    y_mis :: vector[n_mis] ~ dummy()
    y_obs ~ dummy()
    return mi_merge(y_obs, y_mis, Jobs, Jmis,
                    num_elements(Jobs) + n_mis)
end

# Joint blocks allocate only their missing entries. Their single joint density
# is emitted separately, after completing the full row vectors.
_sb_joint_completion = StanBlocks.@slic begin
    n_mis = num_elements(Jmis)
    y_mis :: vector[n_mis] ~ dummy()
    return mi_merge(y_obs, y_mis, Jobs, Jmis, num_elements(Jobs) + n_mis)
end

StanBlocks.@deffun begin
    brm_joint_column(values::vector[n], column::int, width::int,
                     rows::int)::vector[rows] = begin
        @stan_assert n == width * rows
        out = rep_vector(0., rows)
        for row in 1:rows
            out[row] = values[(row - 1) * width + column]
        end
        out
    end
    # The observed carrier fixes the row axis. `completed` includes those
    # observations and the missing coordinates; each row contributes exactly
    # one multivariate density, never an independent observed/missing split.
    @lhs @lpxf brm_joint_observed_lpdf(observed::vector[k], completed::vector[k],
                                      location::vector[k], factor::matrix[k,k])::real =
        multi_normal_cholesky_lpdf(completed, location, factor)
    brm_joint_observed_lpdfs(observed::vector[k], completed::vector[k],
                            location::vector[k], factor::matrix[k,k])::real =
        multi_normal_cholesky_lpdf(completed, location, factor)
    brm_joint_observed_rng(vector[k], completed::vector[k], location::vector[k],
                          factor::matrix[k,k])::vector[k] =
        multi_normal_cholesky_rng(location, factor)
end

# Squared-exponential GP helpers. The data-layout conversion loop lives in a
# Stan function because top-level @slic bodies are deliberately control-flow
# free.
#
# BRM records exact-GP inputs as an N x d matrix so replay and descriptors keep
# their ordinary dense-data shape. `brm_gp_locations` converts its rows to
# Stan's native `array[N] vector[d]` GP carrier once in transformed data.
# `brm_exp_quad_cov` then delegates the whole multidimensional covariance and
# diagonal jitter to Stan's `gp_exp_quad_cov` / `add_diag` built-ins.
#
# `brm_hsgp_sqrt_spd` evaluates the separable d-dimensional squared-exponential
# spectral density at every tensor-product HSGP frequency. `omega2[b, j]` is
# the squared angular frequency for basis row b and predictor axis j.
#
# `brm_periodic_cov` / `brm_hsgp_periodic_sqrt_spd` are the `cov=:periodic`
# siblings (Riutort-Mayol et al. 2023, "periodic kernel"). Stan's
# `gp_periodic_cov` is k(x, x') = sigma^2 exp(-2 sin^2(pi |x - x'| / period) /
# rho^2); with a = 1 / rho^2 and w0 = 2 pi / period its Fourier expansion is
# sigma^2 exp(-a) [I_0(a) + 2 sum_j I_j(a) cos(j w0 (x - x'))], so the
# Hilbert-space basis is cos(j w0 x) / sin(j w0 x) with spectral weight
# q_j = sigma sqrt(2 exp(-a) I_j(a)) on BOTH the cosine and the sine column of
# harmonic j (the constant I_0 harmonic is dropped -- the formula intercept
# owns it). `harmonics[b]` is the harmonic index j of basis column b, computed
# in log space through `log_modified_bessel_first_kind` so a small `rho`
# (large `a`) cannot overflow exp(a).
StanBlocks.@deffun begin
    @stanonly brm_gp_locations(X::matrix[n, d])::vector[n, d] = begin
        locations::vector[n, d]
        for i in 1:n
            locations[i] = to_vector(X[i, :])
        end
        return locations
    end

    @stanonly brm_exp_quad_cov(X::vector[n, d], sigma::real,
                               rho::real, jitter::real)::matrix[n, n] = begin
        return add_diag(gp_exp_quad_cov(X, sigma, rho), jitter)
    end

    @stanonly brm_exp_quad_cov(X::vector[n, d], sigma::real,
                               rho::vector[d], jitter::real)::matrix[n, n] = begin
        return add_diag(gp_exp_quad_cov(X, sigma, rho), jitter)
    end

    @stanonly brm_hsgp_sqrt_spd(omega2::matrix[m, d], sigma::real,
                                 rho::vector[d])::vector[m] = begin
        rv::vector[m]
        scale = sigma
        for axis in 1:d
            scale *= sqrt(rho[axis] * 2.5066282746310002)
        end
        for b in 1:m
            exponent = 0.
            for axis in 1:d
                exponent += rho[axis] * rho[axis] * omega2[b, axis]
            end
            rv[b] = scale * exp(-0.25 * exponent)
        end
        return rv
    end

    @stanonly brm_hsgp_multigroup_weights(beta::matrix[k, m], omega2::matrix[m, d],
                                           rho::vector[d], L::matrix[k, k],
                                           tau::real)::matrix[k, m] = begin
        rv::matrix[k, m]
        Omega = multiply_lower_tri_self_transpose(L)
        for b in 1:m
            exponent = 0.
            for axis in 1:d
                exponent += rho[axis] * rho[axis] * omega2[b, axis]
            end
            C::matrix[k, k]
            for j in 1:k
                for i in 1:k
                    C[i, j] = exp(-exponent * tau * (1 - Omega[i, j]))
                end
                C[j, j] = 1.000001
            end
            rv[:, b] = cholesky_decompose(C) * beta[:, b]
        end
        return rv
    end

    @stanonly brm_hsgp_multigroup_coordinate_weights(z::matrix[n_grid, m],
            omega2::matrix[m, d], rho::vector[d], coordinates::matrix[n_levels, n_space],
            center::vector[n_space], scale::vector[n_space], lambda::real,
            k::int, method::int)::matrix[n_levels, m] = begin
        rv::matrix[n_levels, m]
        A::matrix[n_levels, k * n_space]
        V::matrix[n_levels, n_grid ÷ k]
        for b in 1:m
            exponent = 0.
            for axis in 1:d
                exponent += rho[axis] * rho[axis] * omega2[b, axis]
            end
            r = lambda / sqrt(exponent)
            for axis in 1:n_space
                S::matrix[k, n_levels]
                if method == 1
                    # inducing points: the grid kernel's Cholesky solve
                    h = sqrt(square(scale[axis]) + square(r / 1.5))
                    Ka::matrix[k, k]
                    for j in 1:k
                        for i in 1:k
                            Ka[i, j] = exp(-square(h * (i - j)) / (2 * square(r)))
                        end
                        Ka[j, j] = 1.000000001
                    end
                    # relative to the nearest grid point, which the
                    # normalization cancels: finite at any range
                    for i in 1:n_levels
                        dx = coordinates[i, axis] - center[axis]
                        shift = square(dx - h * (round(dx / h + (k + 1) / 2.) - (k + 1) / 2.))
                        for p in 1:k
                            S[p, i] = exp(-(square(dx - h * (p - (k + 1) / 2.)) - shift) /
                                          (2 * square(r)))
                        end
                    end
                    S = mdivide_left_tri_low(cholesky_decompose(Ka), S)
                else
                    # Hilbert space: the box's sine basis, spectrally weighted
                    L = sqrt(square(scale[axis]) + square(3.2 * r))
                    nu1 = 3.141592653589793 / (2 * L)
                    for i in 1:n_levels
                        for p in 1:k
                            S[p, i] = sin(p * nu1 * (coordinates[i, axis] - center[axis] + L)) *
                                exp(-square(r) / 4 * (square(p * nu1) - square(nu1)))
                        end
                    end
                end
                for i in 1:n_levels
                    len = sqrt(dot_self(S[:, i]))
                    for p in 1:k
                        A[i, (axis - 1) * k + p] = S[p, i] / len
                    end
                end
            end
            # Contract the grid weights with the axes' features one axis at a
            # time, axis 1 (the fastest index) first, as matrix products.
            V = A[:, 1:k] * to_matrix(z[:, b], k, n_grid ÷ k)
            n = n_grid ÷ k
            for axis in 2:n_space
                n = n ÷ k
                for q in 1:n
                    V[:, q] = rows_dot_product(A[:, ((axis - 1) * k + 1):(axis * k)],
                                               V[:, (k * (q - 1) + 1):(k * q)])
                end
            end
            rv[:, b] = V[:, 1]
        end
        return rv
    end

    @stanonly brm_hsgp_multigroup_inducing_weights(z::matrix[n_points, m],
            omega2::matrix[m, d], rho::vector[d], coordinates::matrix[n_levels, n_space],
            positions::matrix[n_points, n_space], lambda::real)::matrix[n_levels, m] = begin
        rv::matrix[n_levels, m]
        Kuu::matrix[n_points, n_points]
        S::matrix[n_points, n_levels]
        for b in 1:m
            exponent = 0.
            for axis in 1:d
                exponent += rho[axis] * rho[axis] * omega2[b, axis]
            end
            r2 = square(lambda) / exponent
            for q in 1:n_points
                for p in 1:n_points
                    t = 0.
                    for axis in 1:n_space
                        t += square(positions[p, axis] - positions[q, axis])
                    end
                    Kuu[p, q] = exp(-t / (2 * r2))
                end
                Kuu[q, q] = 1.00000001
            end
            for i in 1:n_levels
                for p in 1:n_points
                    t = 0.
                    for axis in 1:n_space
                        t += square(coordinates[i, axis] - positions[p, axis])
                    end
                    S[p, i] = t
                end
                # relative to the nearest position, which the normalization
                # cancels: finite at any range
                shift = S[1, i]
                for p in 2:n_points
                    shift = fmin(shift, S[p, i])
                end
                for p in 1:n_points
                    S[p, i] = exp(-(S[p, i] - shift) / (2 * r2))
                end
            end
            S = mdivide_left_tri_low(cholesky_decompose(Kuu), S)
            for i in 1:n_levels
                rv[i, b] = dot_product(S[:, i], z[:, b]) / sqrt(dot_self(S[:, i]))
            end
        end
        return rv
    end

    @stanonly brm_hsgp_log_sqrt_spd(omega2::matrix[m, d], sigma::real,
                                     rho::vector[d])::vector[m] = begin
        rv::vector[m]
        log_scale = log(sigma)
        for axis in 1:d
            log_scale += 0.5 * (log(rho[axis]) + 0.9189385332046727)
        end
        for b in 1:m
            exponent = 0.
            for axis in 1:d
                exponent += rho[axis] * rho[axis] * omega2[b, axis]
            end
            rv[b] = log_scale - 0.25 * exponent
        end
        return rv
    end

    # The Matérn siblings of the two above (`hsgp(...; cov=:matern12 |
    # :matern32 | :matern52)`, decision 0l5dowx): the square root of the
    # d-dimensional Matérn spectral density of smoothness `nu`,
    # `sigma^2 2^d pi^(d/2) Gamma(nu + d/2) (2nu)^nu / Gamma(nu) * prod(rho)
    # * (2nu + sum_j rho_j^2 omega2[b, j])^-(nu + d/2)`, at every basis row.
    # Same formula as `StatisticalPreparation.hsgp_matern_sqrt_spd`; in one
    # dimension it is Stan's `diagSPD_Matern12/32/52` of EpiNow2.
    @stanonly brm_hsgp_matern_log_sqrt_spd(omega2::matrix[m, d], sigma::real,
                                            rho::vector[d], nu::real)::vector[m] = begin
        rv::vector[m]
        log_scale = log(sigma) + 0.5 * (d * 0.6931471805599453 +
            0.5 * d * 1.1447298858494002 + lgamma(nu + 0.5 * d) - lgamma(nu) +
            nu * log(2. * nu))
        for axis in 1:d
            log_scale += 0.5 * log(rho[axis])
        end
        for b in 1:m
            q = 2. * nu
            for axis in 1:d
                q += rho[axis] * rho[axis] * omega2[b, axis]
            end
            rv[b] = log_scale - 0.5 * (nu + 0.5 * d) * log(q)
        end
        return rv
    end

    @stanonly brm_hsgp_matern_sqrt_spd(omega2::matrix[m, d], sigma::real,
                                        rho::vector[d], nu::real)::vector[m] = begin
        return exp(brm_hsgp_matern_log_sqrt_spd(omega2, sigma, rho, nu))
    end

    @stanonly brm_hsgp_scale_fraction(log_scale::real, c::real)::real = begin
        if c == 0.
            return 0.
        end
        return c * log_scale
    end

    @stanonly brm_hsgp_remaining_scale_fraction(log_scale::real, c::real)::real = begin
        if c == 1.
            return 0.
        end
        return (1. - c) * log_scale
    end

    @stanonly brm_hsgp_centered_log_scale(log_scale::vector[m],
                                           c::vector[m])::vector[m] = begin
        rv::vector[m]
        for b in 1:m
            rv[b] = brm_hsgp_scale_fraction(log_scale[b], c[b])
        end
        return rv
    end

    @stanonly brm_hsgp_remaining_log_scale(log_scale::vector[m],
                                            c::vector[m])::vector[m] = begin
        rv::vector[m]
        for b in 1:m
            rv[b] = brm_hsgp_remaining_scale_fraction(log_scale[b], c[b])
        end
        return rv
    end

    @stanonly brm_periodic_cov(X::matrix[n, 1], sigma::real, rho::real,
                               period::real, jitter::real)::matrix[n, n] = begin
        return add_diag(gp_periodic_cov(to_array_1d(col(X, 1)), sigma, rho, period),
                        jitter)
    end

    @stanonly brm_hsgp_periodic_sqrt_spd(harmonics::vector[m], sigma::real,
                                          rho::real)::vector[m] = begin
        rv::vector[m]
        a = 1. / (rho * rho)
        base = log(sigma) + 0.5 * (log(2.) - a)
        for b in 1:m
            rv[b] = exp(base + 0.5 * log_modified_bessel_first_kind(harmonics[b], a))
        end
        return rv
    end

    # The spectral weights of the kernel an HSGP term's data code selects
    # (`hsgp(...; cov=cov_by(code, K1, K2, …))`, decision 0a7g2lw): `kernel` is
    # its family, 1 squared exponential, 2 Matérn of smoothness `nu`, 3
    # periodic, whose `omega2` is one column of harmonic indices and whose
    # length scale is the one in `rho`. The kernel is data, so one Stan program
    # serves every code of the term.
    @stanonly brm_hsgp_kernel_sqrt_spd(omega2::matrix[m, d], sigma::real,
                                        rho::vector[d], kernel::int,
                                        nu::real)::vector[m] = begin
        if kernel == 3
            return brm_hsgp_periodic_sqrt_spd(col(omega2, 1), sigma, rho[1])
        end
        if kernel == 2
            return brm_hsgp_matern_sqrt_spd(omega2, sigma, rho, nu)
        end
        return brm_hsgp_sqrt_spd(omega2, sigma, rho)
    end

    # A model-derived HSGP axis is not available while Julia materialises the
    # data dictionary, so its eigenfunctions have to be evaluated inside Stan.
    # `omega2`, `center`, and `L` still describe one FIXED approximation domain;
    # only the locations `x` vary with the sampled latent predictor.
    @stanonly brm_hsgp_basis_1d(x::vector[n], omega2::matrix[m, 1],
                                center::real, L::real)::matrix[n, m] = begin
        PHI::matrix[n, m]
        inv_sqrt_L = 1. / sqrt(L)
        for b in 1:m
            omega = sqrt(omega2[b, 1])
            for i in 1:n
                PHI[i, b] = inv_sqrt_L * sin(omega * (x[i] - center + L))
            end
        end
        return PHI
    end

    # Remove the intercept and linear-x directions from a one-dimensional
    # HSGP basis. At a degenerate all-equal x draw the linear direction is the
    # intercept, so centering alone is the well-defined limiting projection.
    # This keeps a separately declared population slope interpretable while
    # the HSGP carries only residual nonlinear shape.
    @stanonly brm_hsgp_orthogonalize_linear(PHI::matrix[n, m],
                                             x::vector[n])::matrix[n, m] = begin
        out::matrix[n, m]
        x_centered = x - mean(x)
        x_ss = dot_self(x_centered)
        for b in 1:m
            phi_centered = col(PHI, b) - mean(col(PHI, b))
            if x_ss > 1e-12
                phi_centered = phi_centered - x_centered *
                    (dot_product(x_centered, phi_centered) / x_ss)
            end
            for i in 1:n
                out[i, b] = phi_centered[i]
            end
        end
        return out
    end

    # Remove the intercept direction from a one-dimensional HSGP basis:
    # every column centered over the rows, so the term sums to zero over
    # them at every draw (`orthogonal_to=:intercept`).
    @stanonly brm_hsgp_center_columns(PHI::matrix[n, m])::matrix[n, m] = begin
        out::matrix[n, m]
        for b in 1:m
            phi_centered = col(PHI, b) - mean(col(PHI, b))
            for i in 1:n
                out[i, b] = phi_centered[i]
            end
        end
        return out
    end

    # A grouped HSGP's value: row i is `dot(PHI[i, :], W[group_idx[i], :])`,
    # computed level by level as one basis-block x weights product, the work
    # of one ungrouped field. `PHI_by_level` is `PHI` with its rows sorted by
    # level (`level_order = sort_indices_asc(group_idx)`, `level_sorted` the
    # sorted levels), both data, so the sort happens once in transformed data;
    # each run of equal levels is one level's rows. Gathering `W[group_idx, :]`
    # for `rows_dot_product` instead costs about six times as much (snag
    # grouped-correlat-68e4a63c).
    @stanonly brm_hsgp_by_level_rows(PHI_by_level::matrix[n, m], W::matrix[k, m],
            level_order::int[n], level_sorted::int[n])::vector[n] = begin
        rv::vector[n]
        first_row = 1
        while first_row <= n
            level = level_sorted[first_row]
            last_row = first_row
            while last_row < n && level_sorted[last_row + 1] == level
                last_row += 1
            end
            rv[level_order[first_row:last_row]] =
                PHI_by_level[first_row:last_row, :] * W[level, :]'
            first_row = last_row + 1
        end
        return rv
    end

    # Contract the spatial and Fourier bases without an observation-sized
    # tensor-product basis. The raw weights are column-major: one spatial
    # field for each Fourier column.
    @stanonly brm_hsgp_space_periodic_rows(
            PHI_space::matrix[n_locations, n_space_basis],
            PHI_period::matrix[n_obs, n_period_basis],
            at::int[n_obs], beta_raw::vector[n_space_basis * n_period_basis],
            space_scale::vector[n_space_basis],
            period_scale::vector[n_period_basis])::vector[n_obs] = begin
        fields::matrix[n_locations, n_period_basis]
        rv::vector[n_obs]
        for j in 1:n_period_basis
            weights = segment(beta_raw, (j - 1) * n_space_basis + 1, n_space_basis)
            fields[:, j] = PHI_space * (space_scale .* weights)
        end
        for i in 1:n_obs
            rv[i] = 0.
            for j in 1:n_period_basis
                rv[i] += fields[at[i], j] * PHI_period[i, j] * period_scale[j]
            end
        end
        return rv
    end

    # Per-group spectral weights for hyper-predictor models: row g is
    # `brm_hsgp_sqrt_spd` at group g's own (rho, sigma), a groups x basis
    # matrix that scales the level weights (`_sb_hsgp_by_hyper_model`). The
    # loop is why this is a `@deffun` — `@slic` bodies cannot contain control
    # flow. The rho floor applies uniformly: sampled shared hypers already
    # carry it as a bound, predicted ones arrive unfloored and are floored here
    # per element.
    @stanonly brm_hsgp_by_hyper_sqrt_spd(omega2::matrix[m, d],
            rho_vec::vector[gcount], sigma_vec::vector[gcount],
            rho_lower::real)::matrix[gcount, m] = begin
        rv::matrix[gcount, m]
        for g in 1:gcount
            rho_g = fmax(rho_vec[g], rho_lower)
            sqrt_spd_g = brm_hsgp_sqrt_spd(
                omega2, sigma_vec[g], rep_vector(rho_g, d))
            for b in 1:m
                rv[g, b] = sqrt_spd_g[b]
            end
        end
        return rv
    end

    # The Matérn sibling of `brm_hsgp_by_hyper_sqrt_spd`.
    @stanonly brm_hsgp_matern_by_hyper_sqrt_spd(omega2::matrix[m, d],
            rho_vec::vector[gcount], sigma_vec::vector[gcount],
            rho_lower::real, nu::real)::matrix[gcount, m] = begin
        rv::matrix[gcount, m]
        for g in 1:gcount
            rho_g = fmax(rho_vec[g], rho_lower)
            sqrt_spd_g = brm_hsgp_matern_sqrt_spd(
                omega2, sigma_vec[g], rep_vector(rho_g, d), nu)
            for b in 1:m
                rv[g, b] = sqrt_spd_g[b]
            end
        end
        return rv
    end

    # The sibling of `brm_hsgp_by_hyper_sqrt_spd` whose kernel a data code
    # selects (`brm_hsgp_kernel_sqrt_spd`; a grouped term lists no periodic one).
    @stanonly brm_hsgp_kernel_by_hyper_sqrt_spd(omega2::matrix[m, d],
            rho_vec::vector[gcount], sigma_vec::vector[gcount],
            rho_lower::real, kernel::int, nu::real)::matrix[gcount, m] = begin
        rv::matrix[gcount, m]
        for g in 1:gcount
            rho_g = fmax(rho_vec[g], rho_lower)
            sqrt_spd_g = brm_hsgp_kernel_sqrt_spd(
                omega2, sigma_vec[g], rep_vector(rho_g, d), kernel, nu)
            for b in 1:m
                rv[g, b] = sqrt_spd_g[b]
            end
        end
        return rv
    end
end

# Exact latent squared-exponential GP. The non-centred draw keeps the geometry
# explicit: f = cholesky(K(X, X)) * z. These are direct predictor summands, so
# there is no redundant population beta multiplying the returned draw.
#
# LOCKSTEP: `length_scale(lp, gp(x))` / `sd(lp, gp(x))` override these two
# statements through `Base.merge`, which replaces a matching-named statement
# WHOLESALE -- so `_sb_gp_rho_lhs` reproduces each submodel's `rho` LHS
# character-for-character. Rename `rho`/`rho_iso`, or change its declared type,
# and that table has to change with it. `_sb_gp_submodel` likewise maps each
# submodel NAME back to the value below.
_sb_gp = StanBlocks.@slic begin
    n_obs = dims(X)[1]
    X_gp = brm_gp_locations(X)
    rho   ~ lognormal(0., 1.; lower=0.)
    sigma ~ lognormal(0., 1.; lower=0.)
    z     ~ std_normal(; n=n_obs)
    K = brm_exp_quad_cov(X_gp, sigma, rho, jitter)
    return cholesky_decompose(K) * z
end

_sb_gp_aniso = StanBlocks.@slic begin
    n_obs = dims(X)[1]
    n_axes = dims(X)[2]
    X_gp = brm_gp_locations(X)
    rho :: vector[n_axes] ~ lognormal(0., 1.; lower=0.)
    sigma ~ lognormal(0., 1.; lower=0.)
    z     ~ std_normal(; n=n_obs)
    K = brm_exp_quad_cov(X_gp, sigma, rho, jitter)
    return cholesky_decompose(K) * z
end

# Exact periodic GP (`gp(x; cov=:periodic, period=...)`): one axis, Stan's
# native `gp_periodic_cov`. `period` is a formula constant bound as data.
_sb_gp_periodic = StanBlocks.@slic begin
    n_obs = dims(X)[1]
    rho   ~ lognormal(0., 1.; lower=0.)
    sigma ~ lognormal(0., 1.; lower=0.)
    z     ~ std_normal(; n=n_obs)
    K = brm_periodic_cov(X, sigma, rho, period, jitter)
    return cholesky_decompose(K) * z
end

# Hilbert-space approximate GP (Riutort-Mayol et al. 2022). `PHI` and
# `omega2` are tensor-product basis data precomputed by Julia. Isotropic and
# anisotropic variants differ only in whether one or d log length scales are
# sampled. As with exact GP, the returned draw is a direct predictor summand.
#
# `rho_lower` is the approximation's validity floor (`_brm_hsgp_rho_lower`),
# supplied as data by the emitter -- scalar here, one entry per axis in the
# `_aniso` spellings. It is the DEFAULT bound only: `length_scale(lp, hsgp(x))`
# replaces this whole statement through `Base.merge`, so an explicit
# declaration sets its own support and this floor does not apply.
_sb_hsgp = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    n_axes = dims(omega2)[2]
    rho_iso  ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    rho = rep_vector(rho_iso, n_axes)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    return PHI * (sqrt_spd .* beta_raw)
end

_sb_hsgp_aniso = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    n_axes = dims(omega2)[2]
    rho :: vector[n_axes] ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    return PHI * (sqrt_spd .* beta_raw)
end

# Per-frequency partial centering. `c=0` is the historical standardized
# coordinate and `c=1` is the model-scale spectral weight. The scalar helper
# calls deliberately special-case the endpoints so `0 * -Inf` never becomes
# NaN when a high-frequency physical scale underflows.
_sb_hsgp_partial = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    n_axes = dims(omega2)[2]
    rho_iso ~ lognormal(0., 1.; lower=rho_lower)
    sigma ~ lognormal(0., 1.; lower=0.)
    rho = rep_vector(rho_iso, n_axes)
    log_sqrt_spd = brm_hsgp_log_sqrt_spd(omega2, sigma, rho)
    centered_log_scale = brm_hsgp_centered_log_scale(log_sqrt_spd, centeredness)
    remaining_log_scale = brm_hsgp_remaining_log_scale(log_sqrt_spd, centeredness)
    beta_partial :: vector[n_basis] ~ normal(0., exp(centered_log_scale))
    return PHI * (exp(remaining_log_scale) .* beta_partial)
end

_sb_hsgp_partial_aniso = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    n_axes = dims(omega2)[2]
    rho :: vector[n_axes] ~ lognormal(0., 1.; lower=rho_lower)
    sigma ~ lognormal(0., 1.; lower=0.)
    log_sqrt_spd = brm_hsgp_log_sqrt_spd(omega2, sigma, rho)
    centered_log_scale = brm_hsgp_centered_log_scale(log_sqrt_spd, centeredness)
    remaining_log_scale = brm_hsgp_remaining_log_scale(log_sqrt_spd, centeredness)
    beta_partial :: vector[n_basis] ~ normal(0., exp(centered_log_scale))
    return PHI * (exp(remaining_log_scale) .* beta_partial)
end

# Periodic Hilbert-space basis (`hsgp(x; k, cov=:periodic, period=...)`).
# `PHI` holds the `2k` cosine/sine columns precomputed by Julia and
# `harmonics` the harmonic index of each column; there is no boundary factor
# and no domain, so nothing here is data-derived except the axis itself. The
# parameter names deliberately match `_sb_hsgp` (`rho_iso`, `sigma`,
# `beta_raw`) so the term-prior addresses and descriptor roles are shared.
# `rho_lower` is the periodic validity floor (`_brm_hsgp_periodic_rho_lower`).
_sb_hsgp_periodic = StanBlocks.@slic begin
    n_basis = dims(harmonics)[1]
    rho_iso  ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    sqrt_spd = brm_hsgp_periodic_sqrt_spd(harmonics, sigma, rho_iso)
    return PHI * (sqrt_spd .* beta_raw)
end

# Separable spatial squared-exponential × periodic covariance. One spatial
# length scale is shared across every harmonic field; the second controls the
# periodic kernel. Each Fourier column owns spatial basis weights.
_sb_hsgp_space_periodic = StanBlocks.@slic begin
    n_space_basis = dims(omega2_space)[1]
    n_period_basis = dims(harmonics)[1]
    n_space_axes = dims(omega2_space)[2]
    rho :: vector[2] ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_space_basis * n_period_basis)
    rho_space = rep_vector(rho[1], n_space_axes)
    space_scale = brm_hsgp_sqrt_spd(omega2_space, sigma, rho_space)
    period_scale = brm_hsgp_periodic_sqrt_spd(harmonics, 1., rho[2])
    return brm_hsgp_space_periodic_rows(
        PHI_space, PHI_period, at, beta_raw, space_scale, period_scale)
end

# One-dimensional HSGP over a model-derived vector. Unlike `_sb_hsgp`, PHI is
# evaluated at runtime because `x` may be a sampled linear predictor or an
# assignment such as `x = exp(log_x)`. The approximation domain and spectral
# frequencies remain formula constants/data, so the length-scale validity
# floor is still a legal static Stan parameter bound.
_sb_hsgp_latent = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    PHI = brm_hsgp_basis_1d(x, omega2, center, L)
    rho_iso  ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    rho = rep_vector(rho_iso, 1)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    return PHI * (sqrt_spd .* beta_raw)
end

_sb_hsgp_latent_orthogonal = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    PHI_raw = brm_hsgp_basis_1d(x, omega2, center, L)
    PHI = brm_hsgp_orthogonalize_linear(PHI_raw, x)
    rho_iso  ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    rho = rep_vector(rho_iso, 1)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    return PHI * (sqrt_spd .* beta_raw)
end

_sb_hsgp_latent_centered = StanBlocks.@slic begin
    n_basis = dims(omega2)[1]
    PHI_raw = brm_hsgp_basis_1d(x, omega2, center, L)
    PHI = brm_hsgp_center_columns(PHI_raw)
    rho_iso  ~ lognormal(0., 1.; lower=rho_lower)
    sigma    ~ lognormal(0., 1.; lower=0.)
    beta_raw ~ std_normal(; n=n_basis)
    rho = rep_vector(rho_iso, 1)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    return PHI * (sqrt_spd .* beta_raw)
end

# Per-group HSGP. Length-scale/marginal-SD hyperparameters are shared across
# groups (decision 7p44fo); only tensor-basis weights vary by group.
#
# The spectral weights scale the groups x basis weight matrix, never the rows x
# basis basis `PHI`, and `brm_hsgp_by_level_rows` multiplies each level's basis
# rows by that level's scaled weights: one rows x basis pass in all and no
# rows x basis intermediate (snag grouped-correlat-68e4a63c). The level sort
# reads data only, so it is transformed data.
_sb_hsgp_by = StanBlocks.@slic begin
    n_axes = dims(omega2)[2]
    level_order = sort_indices_asc(group_idx)
    PHI_by_level = PHI[level_order, :]
    level_sorted = group_idx[level_order]
    rho_iso ~ lognormal(0., 1.; lower=rho_lower)
    sigma   ~ lognormal(0., 1.; lower=0.)
    rho = rep_vector(rho_iso, n_axes)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    beta_scaled = diag_post_multiply(beta, sqrt_spd)
    return brm_hsgp_by_level_rows(PHI_by_level, beta_scaled, level_order, level_sorted)
end

_sb_hsgp_by_aniso = StanBlocks.@slic begin
    n_axes = dims(omega2)[2]
    level_order = sort_indices_asc(group_idx)
    PHI_by_level = PHI[level_order, :]
    level_sorted = group_idx[level_order]
    rho :: vector[n_axes] ~ lognormal(0., 1.; lower=rho_lower)
    sigma ~ lognormal(0., 1.; lower=0.)
    sqrt_spd = brm_hsgp_sqrt_spd(omega2, sigma, rho)
    beta_scaled = diag_post_multiply(beta, sqrt_spd)
    return brm_hsgp_by_level_rows(PHI_by_level, beta_scaled, level_order, level_sorted)
end

# A submodel that reads its level-by-column matrix through the input `input`
# (the grouped HSGP's weight block `beta`) reads `L_level * input` instead: the
# same body with the levels of every column correlated by `L_level`, the lower
# Cholesky factor of a level correlation (src/level_correlation.jl).
function _sb_level_correlated_input(base::StanBlocks.SlicModel, input::Symbol)
    level = Symbol(input, :_level)
    substitute(x) = x === input ? level :
        x isa Expr ? Expr(x.head, map(substitute, x.args)...) : x
    body = Expr(:block, :($level = L_level * $input), map(substitute, base.model.args)...)
    _sb_slic(body, base.data, base)
end

# `hsgp(x...; by=g, cor=Omega)`: every basis function's group weights are
# `L_level * z`, i.e. `MVN(0, S(omega_j) * Omega)` after spectral scaling — the
# intrinsic coregionalisation model over the levels of `g`.
_sb_hsgp_by_levelcor = _sb_level_correlated_input(_sb_hsgp_by, :beta)

_sb_hsgp_by_aniso_levelcor = _sb_level_correlated_input(_sb_hsgp_by_aniso, :beta)

# `hsgp(...; cov=:matern12 | :matern32 | :matern52)` (decision 0l5dowx): the
# squared-exponential submodel with its spectral density replaced by the
# Matérn one of smoothness `nu`, a data input (`_sb_hsgp_spectrum_inputs!`), so
# the three Matérn kernels share one Stan program. Basis, parameters, priors and floors are the
# sibling's, so term-prior addresses and descriptor roles are shared; the
# emitter names the variant `<sibling>_matern` (`_sb_hsgp_spectrum_submodel`).
const _SB_HSGP_MATERN_SPECTRA = (brm_hsgp_sqrt_spd=:brm_hsgp_matern_sqrt_spd,
                                 brm_hsgp_log_sqrt_spd=:brm_hsgp_matern_log_sqrt_spd)
function _sb_hsgp_matern_spectrum(base::StanBlocks.SlicModel)
    replaced = Ref(0)
    function substitute(x)
        x isa Expr || return x
        args = map(substitute, x.args)
        if x.head === :call && haskey(_SB_HSGP_MATERN_SPECTRA, x.args[1])
            replaced[] += 1
            return Expr(:call, _SB_HSGP_MATERN_SPECTRA[x.args[1]], args[2:end]..., :nu)
        end
        Expr(x.head, args...)
    end
    body = Expr(:block, map(substitute, base.model.args)...)
    replaced[] == 1 || error(
        "sbimpl: internal error — a Matérn HSGP variant expects one spectral " *
        "density call in its squared-exponential sibling, found $(replaced[])")
    _sb_slic(body, base.data, base)
end

_sb_hsgp_matern = _sb_hsgp_matern_spectrum(_sb_hsgp)
_sb_hsgp_aniso_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_aniso)
_sb_hsgp_latent_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_latent)
_sb_hsgp_latent_orthogonal_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_latent_orthogonal)
_sb_hsgp_latent_centered_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_latent_centered)
_sb_hsgp_by_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_by)
_sb_hsgp_by_aniso_matern = _sb_hsgp_matern_spectrum(_sb_hsgp_by_aniso)
_sb_hsgp_by_levelcor_matern = _sb_level_correlated_input(_sb_hsgp_by_matern, :beta)
_sb_hsgp_by_aniso_levelcor_matern =
    _sb_level_correlated_input(_sb_hsgp_by_aniso_matern, :beta)

# `hsgp(...; cov=cov_by(code, K1, K2, …))` (decision 0a7g2lw): the
# squared-exponential submodel with its spectral density replaced by the one of
# the kernel the code selects (`brm_hsgp_kernel_sqrt_spd`), whose family
# `kernel` and Matérn smoothness `nu` are data inputs. One Stan program serves
# every code. Named `<sibling>_kernel` (`_sb_hsgp_spectrum_submodel`).
function _sb_hsgp_kernel_spectrum(base::StanBlocks.SlicModel)
    replaced = Ref(0)
    function substitute(x)
        x isa Expr || return x
        args = map(substitute, x.args)
        if x.head === :call && x.args[1] === :brm_hsgp_sqrt_spd
            replaced[] += 1
            return Expr(:call, :brm_hsgp_kernel_sqrt_spd, args[2:end]..., :kernel, :nu)
        end
        Expr(x.head, args...)
    end
    body = Expr(:block, map(substitute, base.model.args)...)
    replaced[] == 1 || error(
        "sbimpl: internal error — an HSGP variant with a data-chosen kernel expects " *
        "one spectral density call in its squared-exponential sibling, found $(replaced[])")
    _sb_slic(body, base.data, base)
end

_sb_hsgp_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp)
_sb_hsgp_aniso_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_aniso)
_sb_hsgp_latent_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_latent)
_sb_hsgp_latent_orthogonal_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_latent_orthogonal)
_sb_hsgp_latent_centered_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_latent_centered)
_sb_hsgp_by_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_by)
_sb_hsgp_by_aniso_kernel = _sb_hsgp_kernel_spectrum(_sb_hsgp_by_aniso)
_sb_hsgp_by_levelcor_kernel = _sb_level_correlated_input(_sb_hsgp_by_kernel, :beta)
_sb_hsgp_by_aniso_levelcor_kernel =
    _sb_level_correlated_input(_sb_hsgp_by_aniso_kernel, :beta)

# `hsgp(x...; by=g, cor=multigroup(Omega, tau))`: basis column `b` of the level
# weights is `chol(C_b) * beta[:, b]` with the frequency-dependent multigroup
# coherence `C_b` (`brm_hsgp_multigroup_weights`, src/level_correlation.jl). It
# reads the length scale, so the weights are formed just before the first
# statement that reads `input`, after `rho` exists.
function _sb_multigroup_input(base::StanBlocks.SlicModel, input::Symbol,
        weights=:(brm_hsgp_multigroup_weights($input, omega2, rho, L_level, tau_level)))
    level = Symbol(input, :_level)
    reads(x) = x === input || (x isa Expr && any(reads, x.args))
    substitute(x) = x === input ? level :
        x isa Expr ? Expr(x.head, map(substitute, x.args)...) : x
    stmts = base.model.args
    at = findfirst(reads, stmts)
    body = Expr(:block, stmts[1:at-1]..., :($level = $weights),
                map(substitute, stmts[at:end])...)
    _sb_slic(body, base.data, base)
end

_sb_hsgp_by_multigroup = _sb_multigroup_input(_sb_hsgp_by, :beta)

_sb_hsgp_by_aniso_multigroup = _sb_multigroup_input(_sb_hsgp_by_aniso, :beta)

_sb_hsgp_by_multigroup_coordinates =
    _sb_multigroup_input(_sb_hsgp_by, :beta, _SB_MULTIGROUP_COORDINATE_WEIGHTS)

_sb_hsgp_by_aniso_multigroup_coordinates =
    _sb_multigroup_input(_sb_hsgp_by_aniso, :beta, _SB_MULTIGROUP_COORDINATE_WEIGHTS)

_sb_hsgp_by_multigroup_inducing =
    _sb_multigroup_input(_sb_hsgp_by, :beta, _SB_MULTIGROUP_INDUCING_WEIGHTS)

_sb_hsgp_by_aniso_multigroup_inducing =
    _sb_multigroup_input(_sb_hsgp_by_aniso, :beta, _SB_MULTIGROUP_INDUCING_WEIGHTS)

# `multigroup((x, y); k)`, `lambda` left out: the term declares its own spatial
# scale, log-normal around the coordinates' extent and bounded below where the
# basis resolves every frequency that matters (decision `100gkpq`).
function _sb_multigroup_own_lambda(base::StanBlocks.SlicModel)
    rename(x) = x === :lambda_level ? :lambda :
        x isa Expr ? Expr(x.head, map(rename, x.args)...) : x
    body = Expr(:block, :(lambda ~ lognormal(lambda_location, 1.; lower=lambda_lower)),
                map(rename, base.model.args)...)
    _sb_slic(body, base.data, base)
end

_sb_hsgp_by_multigroup_coordinates_lambda =
    _sb_multigroup_own_lambda(_sb_hsgp_by_multigroup_coordinates)

_sb_hsgp_by_aniso_multigroup_coordinates_lambda =
    _sb_multigroup_own_lambda(_sb_hsgp_by_aniso_multigroup_coordinates)

_sb_hsgp_by_multigroup_inducing_lambda =
    _sb_multigroup_own_lambda(_sb_hsgp_by_multigroup_inducing)

_sb_hsgp_by_aniso_multigroup_inducing_lambda =
    _sb_multigroup_own_lambda(_sb_hsgp_by_aniso_multigroup_inducing)

# `mod` is the SBBRMI caller's module: the `_popefs_generic` bases are
# BRM-owned, so their `base.mod` cannot see consumer-defined custom families.
function _sb_population_prior_model(priors; coefficients::Bool=false, mod::Module=@__MODULE__, matrix_inputs=nothing)
    base = coefficients ? _popefs_generic_coefs : _popefs_generic
    _sb_vector_priors(base, :beta_pop, priors; mod, matrix_inputs)
end

# SBBRMI lowers formula syntax rather than executing numerical code. Inferring
# this whole orchestration method separately for every `BRMI{NamedTuple{...}}`
# made batch construction scale with the corpus's formula types. Leaf emitters
# still dispatch on the original expression values; reuse only this model-wide
# orchestration entry.
Base.@nospecializeinfer function SBBRMI(@nospecialize(brmi::BRMI);
       mod::Module=@__MODULE__, cv_groups=Set{Symbol}(),
       centered_groups=Set{Symbol}(), total_groups=(),
       s2z_groups=(), s2z_rho=nothing, s2z_coordinates=:contrasts, held_out=(),
       resample_covariates=(), _frozen_preproc=nothing, _marginal_id_targets=nothing,
       _s2z_generated=nothing, _source::BRMI=brmi, _component_output=nothing,
       _member_cv_groups=nothing, _replay::Bool=false)
    previous = _sb_enter_flag_names!(_brm_operation_entries(brmi))
    try
        return _sb_build(brmi; mod, cv_groups, centered_groups, total_groups, s2z_groups, s2z_rho,
            s2z_coordinates, held_out, resample_covariates, _frozen_preproc, _marginal_id_targets,
            _s2z_generated, _source, _component_output, _member_cv_groups, _replay)
    finally
        _sb_leave_flag_names!(previous)
    end
end
Base.@nospecializeinfer function _sb_build(@nospecialize(brmi::BRMI); mod::Module, cv_groups,
       centered_groups, total_groups, s2z_groups, s2z_rho, s2z_coordinates, held_out,
       resample_covariates, _frozen_preproc, _marginal_id_targets, _s2z_generated, _source::BRMI,
       _component_output, _member_cv_groups, _replay::Bool)
    # Every `name = constant(expr)` at its value before anything reads one:
    # replay restores the fitted value from its `:constant` record instead of
    # evaluating `expr` on the new data.
    fit_records = _sb_label_scratch(_frozen_preproc)
    brmi = _brm_evaluate_constants(brmi;
        fitted=(key, source) -> _sb_fitted_constant(fit_records, key, source))
    # Model code follows Julia, also in a model no builder finalized. What reads the
    # cells of a plate output is respelled for this backend, so the parent is the model
    # before that, as RKBRMI's is. A component's caller reads the cells it returns.
    authored = brmi
    lowered = _brm_julia_values(brmi; final=true, backend=:stan,
        returned=something(_component_output, ()))
    brmi = _brm_resolve_prior_addresses(lowered)
    _brm_check_component_reads(brmi)
    source_parent = lowered === authored || _component_output !== nothing ? brmi :
        _brm_resolve_prior_addresses(authored)
    # A frozen re-emission codes releveled factors over their fitted levels.
    if !isnothing(_frozen_preproc)
        same = source_parent === brmi
        brmi = _sb_fit_factor_levels(brmi, _frozen_preproc)
        source_parent = same ? brmi : _sb_fit_factor_levels(source_parent, _frozen_preproc)
    end
    fresh_covariates = _sb_covariate_selection(brmi,resample_covariates)
    isempty(fresh_covariates) || (brmi = _sb_covariate_brmi(brmi,fresh_covariates))
    cv_groups = cv_groups isa Set ? cv_groups : Set{Symbol}(cv_groups)
    centered_groups = centered_groups isa Set ? centered_groups : Set{Symbol}(centered_groups)
    s2z_selected = Set(s2z_groups isa Symbol ? (s2z_groups,) : s2z_groups)
    both = intersect(cv_groups, centered_groups)
    isempty(both) || error(
        "sbimpl: group(s) $(join(sort!(collect(both)), ", ")) named in BOTH ",
        "`cv_groups` and `centered_groups`. A centered block's sampled ",
        "parameter is the per-group effect itself. Centered emission has no ",
        "cv-tainted non-centered draw surface. Emit the CV artifact ",
        "non-centered, or drop the group from `cv_groups`.")
    both = intersect(s2z_selected, centered_groups)
    isempty(both) || throw(ArgumentError(
        "sbimpl: group(s) $(join(sort!(collect(both)), ", ")) named in BOTH " *
        "`s2z_groups` and `centered_groups`. S2Z carries its own centering " *
        "weights; name the group in exactly one representation."))
    both = intersect(s2z_selected, cv_groups)
    isempty(both) || throw(ArgumentError(
        "sbimpl: group(s) $(join(sort!(collect(both)), ", ")) named in BOTH " *
        "`s2z_groups` and `cv_groups`. S2Z contrast coordinates cannot " *
        "carry a cv taint; drop the group from `cv_groups`."))
    stmts = Any[]
    data = Dict{Symbol,Any}()
    data[_SB_COMPONENT_NAMES_KEY] = Set{Symbol}(_brm_operation_names(brmi))
    isempty(fresh_covariates) || (data[_SB_FRESH_COVARIATES_KEY] = fresh_covariates)
    _replay && (data[_SB_REPLAY_KEY] = true)
    # Side-channel: transform emitters record their fit-time constant + raw
    # reference here (via `_sb_record_preproc!`); popped before `SlicModel` below
    # so it never reaches Stan's data dict. See `PreprocEntry` / `reprocess`.
    data[_SB_PREPROC_KEY] = isnothing(_frozen_preproc) ?
        Dict{Symbol,PreprocEntry}() :
        _SBPreprocContext(Dict{Symbol,PreprocEntry}(), _frozen_preproc)
    data[_SB_BINDINGS_KEY] = Dict{Symbol,NamedTuple}()
    data[_SB_GROUP_COLUMNS_KEY] = Dict{Symbol,Union{Nothing,Some}}()
    isnothing(_member_cv_groups) || (data[_SB_MEMBER_CV_KEY] = Set{Symbol}(_member_cv_groups))
    output_reads = _brm_kernel_output_reads(brmi)
    data[_SB_KERNEL_OUTPUT_READS_KEY] = Set(keys(output_reads))
    # `name = constant(expr)` becomes an ordinary data field before the
    # formula is lowered; only the prior addresses above are read first, and
    # they leave a constant to this step.
    brmi, constants = _brm_resolve_constants(brmi; prefix="sbimpl")
    for c in constants
        _sb_record_preproc!(data, c.name,
            PreprocEntry(:constant, (; c.value, c.node), c.source, false))
    end
    # A data-only assignment becomes a data field the same way, evaluated here
    # from this model's data (user decision `1tb1jrg`).
    brmi, assignments = _brm_resolve_data_assignments(brmi; prefix="sbimpl")
    data[_SB_STICK_CELLS_KEY] = _brm_stick_cells(brmi)
    data[_SB_CELL_FORMULA_BINDINGS_KEY] = Dict(_brm_operation_entries(brmi))
    _sb_renew_flag_names!(_brm_operation_entries(brmi))
    # Predictors whose intercept an ordinal response's thresholds supply: their
    # categorical terms stay treatment-coded (see `_brm_cellmeans_block`).
    data[_SB_THRESHOLD_LOCATED_KEY] = _brm_threshold_located_predictors(brmi)
    _sb_validate_covariance_factor_names(brmi)
    # The shared, backend-neutral pass owns raw-data materialisation,
    # likelihood-decorator claims, and target -> observation row axes. Its
    # input `data` already carries the Stan preprocessing side-channel, which
    # the generic collector leaves untouched.
    prepared = _brm_prepare_model(brmi; program=_brm_prepare_program(brmi; data))
    # Reject logit-scale likelihoods over linked predictors before emission
    # (double link); see `_brm_validate_logit_family_links`.
    _brm_validate_logit_family_links(prepared; prefix="sbimpl")
    context = prepared.context
    # Kernel preparation consumes categorical gather labels after converting
    # them to row indices. Capture declared consumer extents while that raw
    # frame is still present; later predictors and omitted ragged responses
    # must retain the same row axis regardless of emission order.
    declared_extents = Dict{Symbol,Pair{Symbol,Int}}()
    for key in keys(context.target_axes)
        axis = _brm_declared_row_axis(context, key)
        isnothing(axis) || (declared_extents[key] = axis => length(context.data[axis]))
    end
    nodes = Dict(node.name => node for node in _brm_prepared_nodes(prepared))
    prepass = context.prepass
    data[_SB_SKIPPED_ROWS_KEY] = get(prepass, :skipped_rows, Dict{Symbol,Int}())
    # Hyper-predictor statements validate here (they need the term context)
    # and ride the `data` side-channel to their term's emitter; the statement
    # emitter skips them below.
    # Their priors enter a BRM-owned submodel, as a term's do, so a plan carries
    # the model's module too (`_sb_caller_prior_call`).
    data[_SB_HYPER_PLANS_KEY] = map(plan -> Base.merge(plan, (; mod)),
        _sb_collect_hyper_plans(brmi))
    effect_overrides = _sb_prior_overrides(brmi; term_priors=context.term_priors,
        hyper_plans=data[_SB_HYPER_PLANS_KEY], frozen_preproc=_frozen_preproc, mod)
    # Prepass 2: collect brms-style `|ID|` ranef buckets across all sub-formulas,
    # emit one shared ranef_correlated_draws per bucket, and build a lookup
    # `(brmi_key, (id_sym, group_key)) => (bucket_name, col_range, idx_name, suffix)`
    # for per-sub-formula emission below.
    id_buckets = _sb_collect_id_buckets(context)
    ranef_effect_overrides = _sb_ranef_effect_overrides(brmi, id_buckets;
                                                        frozen_preproc=_frozen_preproc)
    ranef_r2d2_overrides = _sb_ranef_r2d2_overrides(brmi, id_buckets,
                                                    effect_overrides;
                                                    frozen_preproc=_frozen_preproc)
    r2d2_overrides = _sb_r2d2_overrides(brmi, id_buckets, effect_overrides;
                                        frozen_preproc=_frozen_preproc)
    hs_overrides = _sb_horseshoe_overrides(brmi, effect_overrides, r2d2_overrides;
                                           frozen_preproc=_frozen_preproc)
    data[_SB_HS_PLANS_KEY] = hs_overrides
    data[_SB_CLASS_BLOCKS_KEY] = _brm_class_blocks(brmi)
    total_plans = _sb_plan_totals(brmi,prepared,effect_overrides,id_buckets,
        ranef_effect_overrides,total_groups; cv_groups,centered_groups,r2d2_overrides,ranef_r2d2_overrides,
        s2z_groups=s2z_selected)
    data[_SB_TOTAL_PLANS_KEY] = total_plans
    # S2Z reparameterises sampled blocks only: a predictor no observed
    # likelihood reaches keeps its block conventional, and StanBlocks re-draws
    # it in generated quantities. The probe is the ordinary program, placed
    # before any cv or held-out mark.
    isnothing(_s2z_generated) && (_s2z_generated = _sb_s2z_generated_predictors(
        prepared, s2z_selected) do
            SBBRMI(source_parent; mod, centered_groups, total_groups=(),
                   resample_covariates, _frozen_preproc, _replay,
                   _marginal_id_targets=_SBMarginalProbe())
        end)
    s2z_plans = _sb_plan_s2zs(brmi,prepared,effect_overrides,s2z_selected,s2z_rho;
                              buckets=id_buckets,sd_overrides=ranef_effect_overrides,
                              ranef_r2d2_overrides,
                              cv_groups,centered_groups,coordinates=s2z_coordinates,
                              generated=_s2z_generated)
    data[_SB_S2Z_PLANS_KEY] = s2z_plans
    for plan in Iterators.flatten((values(total_plans), values(s2z_plans))), key in plan.claimed
        delete!(id_buckets,key)
    end
    gb_terms = _sb_collect_group_block_terms(brmi)
    prior_value_refs = Set{Symbol}()
    _brm_operation_references!(prior_value_refs, effect_overrides)
    _brm_operation_references!(prior_value_refs, ranef_effect_overrides)
    for term in gb_terms
        _brm_operation_references!(prior_value_refs, term.fields)
    end
    # A level correlation (`gr(g; cor=Omega)`) is read by its bucket's draws
    # statement in the prepass below, so its declaration moves ahead of it.
    for bucket in values(id_buckets)
        value = get(bucket, :level_cor, nothing)
        isnothing(value) || push!(prior_value_refs, name(value))
    end
    # A sampled observation/reference scale must be declared before the bucket
    # prepass consumes it.  Opted-in R2D2 models alone move those scalar priors
    # forward; the ordinary statement order stays byte-identical.
    reference_prior_keys = Set{Symbol}(
        ref for decomposition in values(ranef_r2d2_overrides)
            for ref in decomposition.references)
    for spec in values(r2d2_overrides)
        _brm_operation_references!(reference_prior_keys, spec.r2_prior)
    end
    for decomposition in values(ranef_r2d2_overrides), group in decomposition.groups
        _brm_operation_references!(reference_prior_keys, group.r2_prior)
    end
    early_prior_keys = Set{Symbol}()
    if !isempty(reference_prior_keys)
        operation_keys = collect(prepared.order)
        positions = Dict(key => index for (index, key) in pairs(operation_keys))
        missing = setdiff(reference_prior_keys, Set(operation_keys))
        isempty(missing) || error(
            "sbimpl: R2D2 reference scale(s) $(join(sort!(collect(missing)), ", ")) " *
            "are not model declarations")
        function is_scalar_prior(key)
            nc = _as_named_column(brmi.operations[key])
            isnothing(nc) && return false
            op = _as_expr_column(parent(nc))
            (!isnothing(op) && getf(op) === (~)) || return false
            lhs, rhs_raw = getargs(op, 2)
            lhs_nc = _as_named_column(lhs)
            rhs = _as_expr_column(rhs_raw)
            !isnothing(lhs_nc) && name(lhs_nc) === key &&
                parent(lhs_nc) isa MissingColumn && !isnothing(rhs) &&
                _sb_is_scalar_prior(rhs)
        end
        sampled = filter(is_scalar_prior, reference_prior_keys)
        # Move the scalar-prior prefix as a unit, in formula order. This keeps
        # a reference scale whose prior depends on an earlier sampled scalar
        # valid after both declarations move ahead of the ranef prepass.
        last_reference = maximum(key -> positions[key], sampled; init=0)
        union!(early_prior_keys, filter(is_scalar_prior, operation_keys[1:last_reference]))
        # A reference read from data, or computed from other model values, takes
        # the route of every other prior argument below.
        union!(prior_value_refs, setdiff(reference_prior_keys, sampled))
    end
    union!(early_prior_keys, _brm_prior_value_dependencies(prepared.program, prior_value_refs))
    for key in prepared.order
        key in early_prior_keys || continue
        nc = _as_named_column(brmi.operations[key])
        _sb_emit_prepared!(stmts, data, get(nodes, key, nothing), key, parent(nc))
    end
    # Prepass 2a: whole-predictor R2D2 decompositions. Resolved and emitted
    # BEFORE the bucket statement below, which consumes the derived residual
    # scales. Empty unless the formula carries an `effect(..., :) ~ r2d2(...)`
    # statement, so every other model's emission is untouched.
    r2d2_names = _sb_emit_r2d2_params!(stmts, data, r2d2_overrides)
    # Filled by the bucket prepass for a joint `sd(:, ID) ~ r2d2(...;
    # include=...)` block: per scoped predictor, the global simplex positions
    # of its population columns / contrast blocks and its margin reference.
    # Empty for every other model.
    r2d2_joint = Dict{Symbol,NamedTuple}()
    marginal_candidates = NamedTuple[]
    id_lookup = _sb_emit_id_buckets!(stmts, data, id_buckets;
        cv_groups, centered_groups, ranef_effect_overrides, r2d2_names,
        ranef_r2d2_overrides, r2d2_joint, marginal_targets=_marginal_id_targets,
        marginal_candidates, mod)
    # Prepass 2.5: group-block terms. For each `mu ~ f(...)` where f has a
    # _sb_term_group_block declaration, allocate one ranef_correlated_draws
    # block per (f, group-column) pair. Each predictor's own lookup is threaded
    # into _sb_emit! so _sb_sampling_backed! can route declaring terms to their
    # emit hook with that predictor's block name and group-index name in hand.
    group_blocks = _sb_emit_group_blocks!(stmts, data, gb_terms; cv_groups)
    # Prepass 3: target -> observation-source map. Lets purely-intercept
    # linear predictors (`loc ~ 1`, `log(y_scale) ~ 1`) borrow N from the
    # observed `~` target that consumes them, instead of the hash-order
    # `_sb_any_data_symbol(data)` fallback. The shared context discovers this
    # map before either backend emits or executes anything.
    target_obs = context.target_obs
    for key in prepared.order
        key in early_prior_keys && continue
        op = brmi.operations[key]
        nc = _as_named_column(op)
        isnothing(nc) && error("sbimpl: top-level op `$key` is not a NamedColumn")
        declared_extent = get(declared_extents, key, nothing)
        obs_n = if isnothing(declared_extent)
            get(target_obs, key, nothing)
        else
            # The declared frame can be categorical and need not have been
            # emitted yet. Bind its extent without exposing a string column
            # as Stan data or borrowing another likelihood's row count.
            declared_axis, extent = declared_extent
            extent_name = Symbol(:n_rows_, key, :_, declared_axis)
            data[extent_name] = extent
            # A replay frame may have a different number of rows, or none.
            _sb_record_preproc!(data, extent_name,
                PreprocEntry(:axis_extent, nothing, declared_axis, false))
            extent_name
        end
        group_block_lookup = get(group_blocks, key, Dict{Symbol, NamedTuple}())
        _sb_emit_prepared!(stmts, data, get(nodes, key, nothing), key, parent(nc); id_lookup, obs_n, cv_groups,
                  centered_groups, group_block_lookup, effect_overrides, mod,
                  r2d2=(; overrides=r2d2_overrides, names=r2d2_names,
                          joint=r2d2_joint))
    end
    _sb_check_mixture_membership_names(pop!(data, _SB_MIXTURE_MEMBERSHIPS_KEY, ()),
                                       keys(brmi.operations))
    # Captured indexed outputs in a cell need the same shape-aware selection
    # as a model-scope read (fixed-width cells are stored as matrix columns).
    plate_outputs = union(Set(keys(output_reads)), Set(key for (key, op) in
        _brm_operation_entries(brmi) if _sb_plate_output(op, data)))
    map!(stmt -> _sb_late_output_reads(stmt, plate_outputs), stmts, stmts)
    select_cell(name, index) = Expr(:call, brm_plate_cell, name, index)
    map!(stmt -> _brm_plate_cell_refs(select_cell, stmt, plate_outputs), stmts, stmts)
    selections = Set(key for (key, op) in _brm_operation_entries(brmi)
        if _sb_names_selection(op, data))
    isempty(selections) ||
        map!(stmt -> _sb_selection_reads(stmt, selections), stmts, stmts)
    # StanBlocks stores a cell's non-collected output `tot` as `<target>_tot`;
    # a model-scope read of `tot` reads that carrier, adding no second one.
    pop!(data, _SB_KERNEL_OUTPUT_READS_KEY)
    pop!(data, _SB_STICK_CELLS_KEY)
    for (output, target) in output_reads
        carrier = Symbol(target, :_, output)
        map!(stmt -> _sb_subst_model_scope(stmt, output, carrier), stmts, stmts)
    end
    # Post-pass: fuse pure-population Gaussian likelihoods into Stan's
    # `normal_id_glm_lpdf`. Whole-model, because its decisive guard is
    # "this linear predictor is read by exactly one likelihood". Every
    # non-matching model keeps its statements byte for byte.
    _sb_fuse_normal_id_glm!(stmts, data)
    # Settle raw grouping columns against the final statements, before the
    # generic non-Stan drop below could silently remove one a statement reads.
    _sb_settle_group_columns!(stmts, data, pop!(data, _SB_GROUP_COLUMNS_KEY))
    # Pop the preproc side-channel BEFORE building the SlicModel so it never
    # pollutes Stan's data dict.
    bindings = pop!(data, _SB_BINDINGS_KEY)
    pop!(data, _SB_COMPONENT_NAMES_KEY)
    pop!(data, :__brm_collection_buckets__, nothing)
    pop!(data, _SB_MEMBER_CV_KEY, nothing)
    pop!(data, _SB_CELL_FORMULA_BINDINGS_KEY)
    pop!(data, _SB_TOTAL_PLANS_KEY)
    pop!(data, _SB_S2Z_PLANS_KEY)
    pop!(data, _SB_HS_PLANS_KEY)
    pop!(data, _SB_CLASS_BLOCKS_KEY, nothing)
    pop!(data, _SB_HYPER_PLANS_KEY, ())
    pop!(data, _SB_THRESHOLD_LOCATED_KEY)
    pop!(data, _SB_FRESH_COVARIATES_KEY, nothing)
    pop!(data, _SB_REPLAY_KEY, nothing)
    pop!(data, _SB_SKIPPED_ROWS_KEY)
    preproc_ctx = pop!(data, _SB_PREPROC_KEY, Dict{Symbol,PreprocEntry}())
    preproc = preproc_ctx isa _SBPreprocContext ? preproc_ctx.recorded : preproc_ctx
    _sb_check_stored_names(brmi.operations, data, preproc, stmts)
    _sb_prune_prepared_inputs!(data, preproc, stmts)
    _sb_prune_guard_inputs!(data, preproc, stmts)
    _sb_drop_shadowed_data!(data, preproc, stmts)
    # Drop leaked non-Stan data (raw `CategoricalVector`/string predictor columns
    # collected as reprocess provenance). See `_sb_stan_data_part`. This also
    # keeps `reprocess`'s pass-through (step 2) from re-leaking the raw column
    # into `new_data`, since it only passes through keys present in `sb.data`.
    for k in collect(keys(data))
        part = _sb_stan_data_part(data[k], k, stmts)
        part === nothing ? delete!(data, k) : (data[k] = part)
    end
    # A constant nothing reads never reaches the Stan data, so it has nothing
    # to replay either.
    filter!(((key, entry),) -> entry.kind !== :constant || haskey(data, key), preproc)
    # `keys(data)` is now exactly the set of Stan `data` identifiers this model
    # emits. Reject any that collide with a Stan reserved keyword here — with an
    # actionable BRM-level error — instead of returning invalid Stan that only
    # `stanc` catches (snag `reserved-keyword`).
    reserved_cols = sort!(Symbol[k for k in keys(data)
                                 if k in _SB_STAN_RESERVED_IDENTIFIERS])
    isempty(reserved_cols) || error(
        "sbimpl: column name(s) ", join(reserved_cols, ", "), " collide with Stan ",
        "reserved keyword(s). BRM emits each data column verbatim as a Stan `data` ",
        "identifier (e.g. `vector[", first(reserved_cols), "_n] ", first(reserved_cols),
        ";`), which `stanc` rejects with \"Ill-formed identifier\". Rename the ",
        "offending column(s) before building the model — e.g. `lower`/`upper` -> ",
        "`y_lower`/`y_upper` for interval-censored endpoints.")
    body = Expr(:block, stmts...)
    model = _sb_slic(body, data, mod, _sb_declared_observations(body, data, brmi, mod);
                     derived=_sb_derived_data(data, preproc, assignments))
    sb = SBBRMI(source_parent, model, data, preproc, Set{Symbol}(), bindings, _source)
    # A scoped component contributes its returned value to a parent's model;
    # its likelihood can therefore live entirely in that parent.
    if _component_output !== nothing
        for output in (_component_output isa Symbol ? (_component_output,) : _component_output)
            _brm_has_operation(brmi, output) || error(
                "sbimpl: component result `$output` is not declared")
        end
        return sb
    end
    triage = _sb_observation_triage(sb)
    # The activity probe's own build: no warnings, no held-out marks.
    _marginal_id_targets isa _SBMarginalProbe && return sb
    if isnothing(_marginal_id_targets) && !isempty(marginal_candidates) &&
       !isempty(triage.unbound)
        # Omitted responses can leave some margins of a shared `|ID|` block
        # outside every likelihood. StanBlocks' own placement of the emitted
        # per-margin gathers decides which (`_sb_marginal_id_probe`); rebuild
        # once with those margins integrated out of the sampled block. The
        # probe ignores cv marks, so a replay program reduces exactly as the
        # fit it replays.
        build(; cv_groups, held_out, _marginal_id_targets) = SBBRMI(source_parent;
            mod, cv_groups, centered_groups, total_groups, s2z_groups, s2z_rho,
            s2z_coordinates, held_out, resample_covariates, _frozen_preproc,
            _marginal_id_targets, _s2z_generated, _source, _member_cv_groups, _replay)
        probe = isempty(cv_groups) && isnothing(_member_cv_groups) ? sb :
            SBBRMI(source_parent; mod, cv_groups=Set{Symbol}(), centered_groups,
                total_groups, s2z_groups, s2z_rho, s2z_coordinates, held_out=(),
                resample_covariates, _frozen_preproc, _replay,
                _marginal_id_targets=_SBMarginalProbe(), _s2z_generated, _source)
        inactive = _sb_marginal_id_probe(probe, marginal_candidates)
        isempty(inactive) ||
            return build(; cv_groups, held_out, _marginal_id_targets=inactive)
    end
    _sb_triage_emitted(sb, triage)
    _sb_apply_held_out(sb, held_out)
end

_sb_holds_restricted(x::Expr) =
    (x.head === :call && !isempty(x.args) && x.args[1] === StanBlocks.restricted) ||
    any(_sb_holds_restricted, x.args)

# BRM-generated families are values and need no new method world. Preserve
# the public newest-world entry for consumer-defined method-based families
# and extensions. This boundary is used only while compiling a model,
# never during sampling.
"""
    stan_code(sb::SBBRMI) -> String

Return the transpiled Stan source generated from `sb.model`. Forwards
to `StanBlocks.stan_code`. Useful for inspecting what the sbimpl walker
emitted before compiling.
"""
StanBlocks.stan_code(sb::SBBRMI) = Base.invokelatest(StanBlocks.stan_code, sb.model)

"""
    stan_data(sb::SBBRMI) -> Dict

Return the prepared Stan data generated from `sb.model`. Forwards to
`StanBlocks.stan_data` in the current world, preserving visibility of
consumer-defined hooks as in [`stan_code`](@ref). Prefer this over
`StanBlocks.stan_data(sb.model)` when the data may be materialized inside the
same function that built `sb`.
"""
stan_data(sb::SBBRMI) = Base.invokelatest(StanBlocks.stan_data, sb.model)

"""
    stan_data(model::StanBlocks.SlicModel) -> Dict

Return the prepared Stan data for a SLIC model, using the same
world-age-safe boundary as `stan_data(::SBBRMI)`. This is the supported data
entry for a model rebuilt from an emitted `SBBRMI` after construction — for
example a `cv_groups` model whose group index was marked with
`StanBlocks.stan.maybecv` just before tracing. This boundary also preserves
visibility of consumer-defined family hooks in an older compiled caller.
"""
stan_data(model::StanBlocks.SlicModel) =
    Base.invokelatest(StanBlocks.stan_data, model)

"""
    stan_data(model::StanBlocks.StanModel) -> Dict

Return the prepared Stan data of a traced model, such as the result of
`stan_model`, at the same world-age-safe boundary.
"""
stan_data(model::StanBlocks.StanModel) =
    Base.invokelatest(StanBlocks.stan_data, model)

"""
    stan_model(sb::SBBRMI; kwargs...) -> StanModel

Trace `sb.model` end to end. Forwards to `StanBlocks.stan_model` in the
current world, preserving visibility of consumer-defined hooks as in `stan_code`
above. Prefer this over `StanBlocks.stan_model(sb.model)` when the trace may
run inside a function that also built `sb`.
"""
StanBlocks.stan_model(sb::SBBRMI; kwargs...) =
    Base.invokelatest(StanBlocks.stan_model, sb.model; kwargs...)

"""
    stan_instantiate(sb::SBBRMI; kwargs...) -> StanBlocks.StanTarget

Compile `sb.model` via BridgeStan. Forwards to `StanBlocks.stan_instantiate`
in the current world, for the same lowering-time registration reason as
`stan_code` above. Prefer this over `StanBlocks.stan_instantiate(sb.model)`
when the build may run inside a function that also built `sb`.

The target implements `LogDensityProblems`; `target.model` is the
`BridgeStan.StanModel`. Where Stan's own samplers reject a proposal (a
`std::domain_error`, e.g. a positive scale whose unconstrained coordinate is so
large that `exp` overflows before its Gamma prior or the likelihood checks it)
it answers `-Inf` with a `NaN`-filled gradient; other failures follow
`nan_on_error`. Telling a rejection apart needs BridgeStan.jl from BridgeStan's
dogfood line, which BRM's test environment pins (skill `stanblocks-use` §19).
"""
StanBlocks.stan_instantiate(sb::SBBRMI; kwargs...) =
    Base.invokelatest(StanBlocks.stan_instantiate, sb.model; kwargs...)

"""
    transpiles(sb::SBBRMI; re=true) -> Bool

Return `true` if `sb` successfully transpiles to Stan source, `false`
otherwise. Forwards through [`stan_code`](@ref), so — like the rest of the
BRM trace surface — it re-enters the compiler in the current world and is
call-site independent: build + predicate inside one function works on a
freshly built model, while direct `StanBlocks.transpiles(sb.model)` from the
same frame dies with `` `brm_vector_prior_*` is missing `lpxf_expr` ``
(snag `two-sbbrmi-fits-f2beca06`). Set `re=false` to swallow the error and
just return `false`; the default `re=true` rethrows.
"""
transpiles(sb::SBBRMI; re=true) = try
    stan_code(sb)
    return true
catch e
    re && rethrow()
    return false
end

"""
    compiles(sb::SBBRMI; re=true) -> Bool

Return `true` if `sb` successfully transpiles **and** compiles via
BridgeStan (i.e. [`stan_instantiate`](@ref) succeeds), `false` otherwise.
Strictly stronger than [`transpiles`](@ref): a model that transpiles can
still fail to compile if `stanc` rejects the generated Stan or the C++
build fails. Call-site independent for the same lowering-time registration
reason as `transpiles` above. Set `re=false` to swallow the error and just
return `false`; the default `re=true` rethrows.
"""
compiles(sb::SBBRMI; re=true) = try
    stan_instantiate(sb)
    return true
catch e
    re && rethrow()
    return false
end

# The named submodels a display may cite: every module-level `SlicModel`, and
# the single-margin form of each one that has a correlation factor, which a
# one-margin block calls (`_sb_ranef_statement`).
function _sb_display_templates()
    templates = NamedTuple{(:name, :base, :single_margin)}[]
    for name in sort!(names(@__MODULE__; all=true, imported=false))
        isdefined(@__MODULE__, name) || continue
        base = getfield(@__MODULE__, name)
        base isa StanBlocks.SlicModel || continue
        push!(templates, (; name, base, single_margin=false))
        single = _sb_single_margin_ranef(base; strict=false)
        isnothing(single) || single === base ||
            push!(templates, (; name, base=single, single_margin=true))
    end
    templates
end

function _sb_display_configuration(model::StanBlocks.SlicModel, templates)
    body = _sb_display_tree(model.model)
    best = nothing
    for (; name, base, single_margin) in templates
        base.mod === model.mod && isequal(base.data, model.data) || continue
        source = _sb_display_tree(base.model)
        isequal(source, body) && return (; name, single_margin, overrides=Any[])
        Meta.isexpr(source, :block) && Meta.isexpr(body, :block) || continue
        overrides = Any[stmt for stmt in body.args if !any(isequal(stmt), source.args)]
        # A compact configuration must retain some of the named template, and
        # only replace/add named sampling or assignment statements. Never print
        # an unrelated template with its entire implementation overridden.
        0 < length(overrides) < length(body.args) || continue
        all(overrides) do stmt
            Meta.isexpr(stmt, :(=), 2) ||
                (Meta.isexpr(stmt, :call, 3) && stmt.args[1] === :~)
        end || continue
        isnothing(best) || length(overrides) < length(best.overrides) || continue
        # An AST resemblance is not enough: use the supported constructor and
        # require it to reproduce the complete emitted body, data and namespace.
        rebuilt = Base.merge(base, overrides...)
        isequal(_sb_display_tree(rebuilt.model), body) &&
            isequal(rebuilt.data, model.data) && rebuilt.mod === model.mod || continue
        best = (; name, single_margin, overrides)
    end
    best
end

_sb_display_symbols!(out, x::StanBlocks.SlicModel) = _sb_display_symbols!(out, x.model)

# BRM's SLIC submodels and Stan functions are this extension's, and a reader's
# module cannot name an extension module. So the display cites each one by its
# name, and `_sb_display_parts` binds the names its body uses through the
# exported `brm_stan_submodel` (`popefs = BayesianRegressionModels.brm_stan_submodel(:popefs)`).
_sb_display_submodel(name::Symbol) =
    Expr(:call, GlobalRef(BayesianRegressionModels, :brm_stan_submodel), QuoteNode(name))

# A StanBlocks builtin spliced as a value, such as the `restricted` of a
# bounded prior (`_sb_restricted_prior!`), prints by its module path,
# `(StanBlocks.builtin.restricted)(…)`, and a `@slic` body refuses that path
# (a Module binding). Its bare name reads back as the same function: SLIC
# resolves a builtin name before the model's module, so BRM's own
# `restricted` formula marker does not shadow it.
_sb_display_name(x) = x
function _sb_display_name(f::Function)
    builtin = StanBlocks.stan.builtin
    name = nameof(f)
    parentmodule(f) === builtin && isdefined(builtin, name) &&
        getfield(builtin, name) === f ? name : f
end
# The family of a `truncated` prior that is cut again has no name. It prints as the
# call that makes it.
function _sb_display_name(f::StanBlocks.ValueFamily)
    made = _sb_restricted_truncation_call(f)
    isnothing(made) && return f
    value(x) = x isa Symbol ? QuoteNode(x) : x
    Expr(:$, Expr(:call, GlobalRef(BayesianRegressionModels, :_sb_restricted_truncation_family),
        Expr(:parameters, (Expr(:kw, side, value(bound)) for (side, bound) in made[4:end])...),
        map(value, made[1:3])...))
end
# In the body of a BRM submodel, which is read in this module, a function of BRM's has
# its name.
_sb_display_own_name(x) = x
_sb_display_own_name(f::Function) = isdefined(@__MODULE__, nameof(f)) &&
    getfield(@__MODULE__, nameof(f)) === f ? nameof(f) : f
_sb_display_names(x) = _sb_display_own_name(_sb_display_name(x))
_sb_display_names(x::Expr) = Expr(x.head, _sb_display_names.(x.args)...)

# How text read back in the model's module `mod` names the function `f`: the
# name, or an import's alias, under which `mod` holds it, otherwise a path from
# a module `mod` can name, `f`'s own or `Main`, which supplies a family `mod`
# lacks. Each is checked in `mod` to give `f` itself, since `mod` may use the
# function's own name, or `Main`, for something else. `nothing` when none does.
function _sb_display_reference(f::Function, mod::Module)
    holds(owner, name, value) = isdefined(owner, name) && getfield(owner, name) === value
    own, home = nameof(f), parentmodule(f)
    holds(mod, own, f) && return own
    # `names` leaves out an alias made with `using X: f as g`; the name `mod`
    # has for `X` still reaches that function.
    named = holds(home, own, f)
    through = named && holds(mod, nameof(home), home) ? nameof(home) : nothing
    for alias in names(mod; all=true, imported=true)
        startswith(String(alias), "#") && continue
        holds(mod, alias, f) && return alias
        named && isnothing(through) && holds(mod, alias, home) && (through = alias)
    end
    isnothing(through) || return Expr(:., through, QuoteNode(own))
    reference = holds(mod, :Main, Main) ? :Main :
        holds(mod, :Core, Core) && holds(Core, :Main, Main) ? :(Core.Main) : return nothing
    path, owner = (fullname(home)..., own), Main
    for name in (first(path) === :Main ? Base.tail(path) : path)
        owner isa Module && isdefined(owner, name) || return nothing
        owner, reference = getfield(owner, name), Expr(:., reference, QuoteNode(name))
    end
    owner === f ? reference : nothing
end

# A configured statement whose prior is a caller's family
# (`_sb_caller_prior_call`) prints it interpolated, `x ~ ($family)(…)` or
# `x ~ restricted($family, …; lower = 0.0)`: read back in the model's module, the
# merge takes the family itself again, where a bare name would be looked up in
# this module. A family no reference reaches prints as Julia shows it: by its
# module path, which a `@slic` body refuses, or by a bare name `Main` holds,
# where StanBlocks finds the family again.
function _sb_display_override(stmt, mod::Module)
    shown = _sb_display_names(stmt)
    Meta.isexpr(stmt, :call, 3) && stmt.args[1] === :~ || return shown
    i = _sb_prior_family_index(stmt.args[3])
    isnothing(i) && return shown
    prior = shown.args[3].args
    family = prior[i]
    family isa Function &&
        !(parentmodule(family) in (@__MODULE__, BayesianRegressionModels)) || return shown
    reference = _sb_display_reference(family, mod)
    isnothing(reference) && return shown
    Expr(:call, :~, shown.args[2],
        Expr(:call, prior[1:i-1]..., Expr(:$, reference), prior[i+1:end]...))
end

# A submodel BRM assembles statement by statement, such as that of a length
# scale with a formula, is no named submodel with changed statements. The
# display defines it by its body.
_sb_assembled_submodel(body::Expr) = _sb_slic(body, Dict{Symbol,Any}(), @__MODULE__)
function _sb_is_assembled_submodel(x::StanBlocks.SlicModel)
    x.mod === (@__MODULE__) && x.model isa Expr && isempty(x.data) || return false
    rebuilt = _sb_assembled_submodel(x.model)
    isequal(rebuilt.observations, x.observations) && isequal(rebuilt.derived, x.derived)
end

# Julia prints the ternary of an expression as an `if … else … end` block, which a
# `@slic` body refuses. So the text has it as it was written, `(c ? a : b)`.
struct _SBDisplayTernary
    condition
    yes
    no
end
function Base.show(io::IO, x::_SBDisplayTernary)
    print(io, '(')
    for (part, after) in ((x.condition, " ? "), (x.yes, " : "), (x.no, ")"))
        # Parentheses keep `?` and `:` apart from a range or an assignment in a part.
        enclosed = part isa Expr ? !Meta.isexpr(part, (:call, :ref, :.)) || first(part.args) === :(:) :
            part isa Symbol && Base.isoperator(part)
        enclosed && print(io, '(')
        Base.show_unquoted(io, part)
        print(io, enclosed ? ")" : "", after)
    end
end
_sb_display_ternaries(x) = x
function _sb_display_ternaries(x::Expr)
    shown = Expr(x.head, _sb_display_ternaries.(x.args)...)
    Meta.isexpr(x, :if, 3) && !any(arg -> Meta.isexpr(arg, :block), x.args) ?
        _SBDisplayTernary(shown.args...) : shown
end

function _sb_display_parts(sb::SBBRMI)
    templates = _sb_display_templates()
    own = _sb_own_names()
    used = _sb_display_symbols!(Set{Symbol}(keys(sb.data)), sb.model.model)
    definitions = Expr[]
    configurations = Any[]
    display_node(x) = _sb_display_name(x)
    display_node(x::Expr) = Expr(x.head, display_node.(x.args)...)
    display_node(x::GlobalRef) = x.mod === (@__MODULE__) && x.name in own ? x.name : x
    # Binds the value of `constructor` to a name with this `stem`, once per `config`.
    function definition(constructor, config, stem)
        for (prior, alias) in configurations
            isequal(prior, config) && return alias
        end
        shown = constructor()
        index = 1
        while Symbol(stem, index) in used
            index += 1
        end
        alias = Symbol(stem, index)
        push!(used, alias)
        push!(definitions, Expr(:(=), alias, shown))
        push!(configurations, (config, alias))
        alias
    end
    # The body of a submodel BRM assembled is read in BRM's module. So BRM's own
    # functions keep their names, and what the text or the model's module
    # defines is interpolated.
    assembled_node(x) = _sb_display_own_name(display_node(x))
    function assembled_node(x::StanBlocks.SlicModel)
        shown = display_node(x)
        shown isa Symbol && !(shown in own) ? Expr(:$, shown) : shown
    end
    function assembled_node(x::Expr)
        Meta.isexpr(x, :call, 3) && x.args[1] === :~ &&
            !isnothing(_sb_prior_family_index(x.args[3])) &&
            (x = _sb_display_override(x, sb.model.mod))
        Expr(x.head, assembled_node.(x.args)...)
    end
    function display_node(x::StanBlocks.SlicModel)
        config = _sb_display_configuration(x, templates)
        if isnothing(config)
            _sb_is_assembled_submodel(x) || return x
            return definition((; assembled=_sb_display_tree(x.model)), :_sb_assembled_) do
                Expr(:call, GlobalRef(BayesianRegressionModels, :_sb_assembled_submodel),
                    Expr(:quote, assembled_node(x.model)))
            end
        end
        base = _sb_display_submodel(config.name)
        isempty(config.overrides) && !config.single_margin && return config.name
        config.single_margin && (base = Expr(:call,
            GlobalRef(BayesianRegressionModels, :_sb_single_margin_ranef), base))
        constructor = isempty(config.overrides) ? base :
            Expr(:call, GlobalRef(Base, :merge), base,
                 Expr(:quote, Expr(:block,
                     (_sb_display_override(stmt, sb.model.mod) for stmt in config.overrides)...)))
        definition(() -> constructor, config,
            Symbol(config.name, config.single_margin ? :_single_margin_ : :_configured_))
    end
    # A function BRM splices into a cell, such as `brm_linear_read`, also prints by its
    # module path, which a `@slic` body refuses. So the text binds it by name too.
    helpers = Set{Symbol}()
    named(x) = x
    named(x::Expr) = Expr(x.head, named.(x.args)...)
    function named(f::Function)
        name = nameof(f)
        parentmodule(f) === BayesianRegressionModels && !(name in used) &&
            isdefined(BayesianRegressionModels, name) &&
            getfield(BayesianRegressionModels, name) === f || return f
        push!(helpers, name)
        name
    end
    shown = display_node(sb.model.model)
    cited = setdiff!(intersect!(_sb_display_symbols!(Set{Symbol}(), shown), own), keys(sb.data))
    body = _sb_display_ternaries(named(shown))
    submodels = Expr[Expr(:(=), name, _sb_display_submodel(name)) for name in sort!(collect(cited))]
    append!(submodels, Expr(:(=), name, GlobalRef(BayesianRegressionModels, name))
        for name in sort!(collect(helpers)))
    (; submodels, definitions, body)
end

function _sb_plan_unrestricted(x::Expr)
    x.head === :call && length(x.args) >= 2 && x.args[1] === StanBlocks.restricted || return x
    parameters = filter(a -> Meta.isexpr(a, :parameters), x.args[2:end])
    rest = filter(a -> !Meta.isexpr(a, :parameters), x.args[2:end])
    # A `truncated` law that its declaration cuts again (`_sb_restricted_truncation`).
    made = _sb_restricted_truncation_call(first(rest))
    isnothing(made) && return Expr(:call, first(rest), parameters..., rest[2:end]...)
    extra = count(((side, bound),) -> bound === Symbol(:declared_, side), made[4:end])
    Expr(:call, getfield(StanBlocks, first(made)), parameters..., rest[2:end-extra]...)
end

_sb_plan_copy(x::Union{StanBlocks.ValueFamily,StanBlocks.ValueUDF}) = x

_sb_plan_copy(x::StanBlocks.SlicModel) = _sb_slic(
    _sb_plan_copy(x.model), deepcopy(x.data), x)

# A formula predictor term that an extension emitted as a SLIC submodel call,
# such as `effect ~ saturating(dose)` lowered by a `_sb_submodel_rhs!` hook to
# `effect ~ _sb_saturating(; dose=dose)`. A submodel embedded on a non-data
# LHS binds that LHS to its `return` value (stanblocks-use §3), so the target
# is a latent: there is no response to omit. BRM's own response completions
# (`mi(y) ~ …`, imputed joint responses) also emit submodel calls, but their
# formula statement is an observation rather than a predictor, and an omitted
# response under a custom family emits a family call rather than a submodel.
# A submodel without `return` binds nothing; it may carry its own likelihood
# over a keyword-bound column, which this classification cannot see, so it
# keeps its previous role. So does an observation-model submodel (stanblocks-use
# §3 Form A: `return obs` naming the LHS of its own `obs ~ …`): its target is
# the response, omitted.
function _sb_plan_submodel_term(@nospecialize(brmi), target, rhs, mod::Module)
    target isa Symbol && Meta.isexpr(rhs, :call) && !isempty(rhs.args) || return false
    _brm_has_operation(brmi, target) || return false
    raw = _brm_operation(brmi, target)
    _brm_operation_role(something(_named_op(raw), raw)) === :predictor || return false
    head = _brmd_binding(first(rhs.args), mod)
    head isa StanBlocks.SlicModel || return false
    statements = _sb_plan_statements(head.model)
    i = findfirst(s -> Meta.isexpr(s, :return), statements)
    isnothing(i) && return false
    value = first(statements[i].args)
    !(value isa Symbol && any(statements) do s
        Meta.isexpr(s, :call, 3) && s.args[1] === :~ && _sb_plan_lhs_name(s.args[2]) === value
    end)
end

function _generative_plan(sb::SBBRMI, builder, cv_groups)
    parent = deepcopy(sb.parent)
    data = deepcopy(sb.data)
    preproc = deepcopy(sb.preproc)
    body = _sb_plan_copy(sb.model.model)
    model = _sb_slic(body, data, sb.model)
    declarations = _sb_plan_declarations(body, data, parent, sb.model.mod)
    GenerativePlan(parent, model, data, preproc, Tuple(declarations), builder,
                   copy(cv_groups), copy(sb.held_out), deepcopy(sb.bindings))
end

# A response data source's value without its hold-out mark; `nothing` for the
# values-free `maybecv(:y)` a forecast replay binds (`reprocess`), which has none.
function _sb_unmarked_value(sb::SBBRMI, key::Symbol, value)
    key in sb.held_out || return value
    value isa StanBlocks.CVMark && return nothing
    raw = StanBlocks.getvalue(value)
    ismissing(raw) && error(
        "sbimpl: held-out response `$key` carries no recoverable data value; " *
        "rebuild the SBBRMI from its dataframe")
    raw
end

# Mark the response data sources `selected` held out (cv), on top of the ones
# `sb` already holds out.
Base.@nospecializeinfer function _sb_mark_held_out(@nospecialize(sb::SBBRMI), selected)
    for binding in values(sb.bindings)
        get(binding, :condition_response, nothing) in selected && _condition_error(
            binding.logical, binding.condition_response, "the conditioning response must stay observed")
    end
    marked = Dict{Symbol,Any}(sb.data)
    for source in setdiff(selected, sb.held_out)
        marked[source] = StanBlocks.stan.maybecv(source, marked[source])
    end
    model = _sb_slic(sb.model.model, marked, sb.model)
    SBBRMI(sb.parent, model, marked, sb.preproc, union(sb.held_out, selected), sb.bindings,
           sb.source)
end

# A plan retains the model its SBBRMI lowered, so it takes the same entries,
# each reading `plan.model` at the same world-age-safe boundary.
StanBlocks.stan_code(plan::GenerativePlan) = Base.invokelatest(StanBlocks.stan_code, plan.model)

stan_data(plan::GenerativePlan) = Base.invokelatest(StanBlocks.stan_data, plan.model)

StanBlocks.stan_model(plan::GenerativePlan; kwargs...) =
    Base.invokelatest(StanBlocks.stan_model, plan.model; kwargs...)

StanBlocks.stan_instantiate(plan::GenerativePlan; kwargs...) =
    Base.invokelatest(StanBlocks.stan_instantiate, plan.model; kwargs...)

function _sb_mark_resample_groups(sb::SBBRMI, groups; members=Dict{Symbol,Set{Symbol}}())
    marked = Dict{Symbol,Any}(sb.data)
    seen = Set{Symbol}()
    for (key, entry) in sb.preproc
        entry.kind === :group_index || continue
        entry.raw_ref in groups || continue
        marked[key] = StanBlocks.stan.maybecv(key, marked[key])
        push!(seen, entry.raw_ref)
    end
    # A member's selected level coding reaches the shared submodel as the
    # parent's stacked input of every member's index (`prepared`).
    for (key, ports) in members
        record = sb.preproc[key].const_
        hits = 0
        for (inner, outer) in record.prepared
            any(fit -> (e = get(fit.preproc, inner, nothing);
                        e isa PreprocEntry && e.kind === :group_index && e.raw_ref in ports),
                record.fits) || continue
            marked[outer] = StanBlocks.stan.maybecv(outer, marked[outer])
            hits += 1
        end
        hits > 0 || error(
            "sbimpl: resample replay: failed to mark the member group index of ",
            "$(sort!(collect(ports))) in `$key`.")
    end
    # a resampled `cdar` term marked its redrawn-level count itself
    union!(seen, intersect(groups, _sb_cdar_by_columns(sb.preproc)))
    seen == groups || error(
        "sbimpl: resample replay: failed to mark group index provenance for " *
        "$(sort!(collect(setdiff(groups, seen))))")
    model = _sb_slic(sb.model.model, marked, sb.model)
    SBBRMI(sb.parent, model, marked, sb.preproc, copy(sb.held_out), sb.bindings, sb.source)
end

function _sb_reprocess_resample(sb::SBBRMI, new_df, groups, freeze::Bool, held_out, conditions;
        members=(; selection=Dict{Symbol,Set{Symbol}}(), fields=Set{Symbol}()))
    # Redrawing some columns of a joined `|ID|` block conditions on the fitted
    # block the other columns keep reading; a fresh template refits that block
    # on the replay rows, whose coordinates are not the fit's.
    freeze || for (key, bucket) in _sb_collect_id_buckets(sb.parent)
        names = name.(_sb_bucket_group_columns(bucket))
        hit = intersect(names, groups)
        isempty(hit) || length(hit) == length(names) || error(
            "sbimpl: reprocess: `resample_groups` names ", join(("`$c`" for c in hit), ", "),
            " of the shared `|$(first(key))|` block, whose predictors join the columns ",
            join(("`$c`" for c in names), ", "), " by label. Their margins are redrawn ",
            "given the fitted block the other columns keep, which `freeze_constants=false` ",
            "rebuilds on the replay rows; use the default `freeze_constants=true`, or name ",
            "every column of the block.")
    end
    # A fresh template prepares each `cdar` term on the replay rows alone (their
    # levels, a `cor` over them), so there are no fitted levels to draw the redrawn
    # ones given, and the redraw reads the fitted record; not built (todo `1ym8kho`
    # asks how a fresh replay treats a known correlation).
    fresh_cdar = freeze ? Symbol[] :
        sort!(collect(intersect(groups, _sb_cdar_by_columns(sb.preproc))))
    isempty(fresh_cdar) || error(
        "sbimpl: reprocess: `resample_groups` names the `cdar` group column(s) `",
        join(fresh_cdar, "`, `"), "` with `freeze_constants=false`, which rebuilds the ",
        "term on the replay's levels alone; redrawing `cdar` levels is supported with ",
        "the default `freeze_constants=true`.")
    isempty(total_effect_blocks(sb)) || throw(ArgumentError(
        "total-coefficient prediction uses generative_plan(plan,new_df) and transport_draws(...;resample=groups) to share one recovered population draw across new groups; resample_groups does not perform this recovery"))
    isempty(s2z_effect_blocks(sb)) || throw(ArgumentError(
        "S2Z prediction needs recovery-aware draw transport, which is not implemented yet; resample_groups cannot re-draw S2Z contrast coordinates"))
    # Re-emission cannot safely guess constructor-only geometry that SBBRMI did
    # not historically retain.  The public ergonomic path starts from the
    # ordinary non-centred fit; fail if the supplied artifact used a different
    # emission rather than silently changing it while adding CV sizing.
    #
    # `total_groups` is the exception that proves the rule: unlike centered/cv
    # geometry it IS inferable — `sb` was just proven totals-free — so both
    # re-emissions below pin `total_groups=()` to reproduce `sb`'s conventional
    # program. The default `:auto` would integrate totals for an eligible shape
    # and false-trigger the geometry check (for a conventionally-built fit) or
    # emit a totals `cv_template` the cv-contagion assertion cannot see.
    baseline = SBBRMI(sb.parent; mod=sb.model.mod, held_out=sb.held_out,
                      total_groups=(), s2z_groups=())
    stan_code(baseline) == stan_code(sb) || error(
        "sbimpl: `resample_groups` requires an SBBRMI emitted with the default " *
        "non-centered, non-CV constructor. The supplied model used additional " *
        "constructor-time geometry (for example `centered_groups` or existing " *
        "`cv_groups`) that cannot be inferred from SBBRMI. Rebuild the ordinary " *
        "fit artifact, then request `resample_groups` from it.")

    # The template is the program the replay binds `new_df` to, with `groups`
    # cv-contagious. Frozen, it is the fitted model itself, re-emitted from the
    # fitted BRMI: the fitted design, and every response the fit observed in
    # the fit's lowering, so a response `new_df` lacks is predicted given the
    # fit (a forecast). Fresh, it is the model a fit on `new_df` would build,
    # the formula rebound to `new_df` (its design follows `new_df`'s levels;
    # without a response that is the prior program, which `reprocess` refuses
    # to forecast with). The final `reprocess` binds `new_df`, the replay's own
    # `held_out` and the forecast marks.
    cv_template = SBBRMI(
        freeze ? sb.parent : _brm_rebind_brmi(sb.parent, new_df);
        mod=sb.model.mod, cv_groups=groups,
        held_out=(), total_groups=(), s2z_groups=(),
        _frozen_preproc=freeze ? sb.preproc : nothing,
        _member_cv_groups=isempty(members.fields) ? nothing : members.fields)
    _sb_assert_cv_reemission(cv_template, groups)
    preproc = _sb_resample_preproc(sb.preproc, cv_template.preproc, groups, new_df)
    # Each member that groups its own effects by a selected field is its
    # cv-sized re-emission over the levels its replay rows name.
    for (key, ports) in members.selection
        template = get(cv_template.preproc, key, nothing)
        template isa PreprocEntry && template.kind === :collection_cells || error(
            "sbimpl: resample replay: the re-emission lost the member record `$key`.")
        foreach(fit -> _sb_assert_member_cv(fit, ports, key), template.const_.fits)
        preproc[key] = _sb_resampled_member_cells(sb.preproc[key], template, ports, new_df)
    end
    hybrid = SBBRMI(cv_template.parent, cv_template.model, cv_template.data, preproc,
                    Set{Symbol}(), cv_template.bindings)
    prepared = reprocess(hybrid, new_df; freeze_constants=freeze, held_out)
    conditioned = isempty(conditions) ? prepared : _sb_condition_groups(prepared, conditions, groups)
    _sb_mark_resample_groups(conditioned, groups; members=members.selection)
end

# The records whose emission prepares them from the rows it is given even when
# fitted ones are at hand: a walk's step grid and levels, an areal graph, a
# field's mesh, a space × period basis' centring and an outcome's levels.
const _SB_ROW_PREPARED_KINDS = (:rw, :cdar, :car, :gmrf, :space_periodic_hsgp,
    :categorical_outcome, :ordinal_outcome)

# `sb`, a model emitted on `new_df`, with each such record replayed from the
# fitted one, as `reprocess` does. A record the emission lacks (an outcome the
# new rows do not hold) has nothing to replay.
function _sb_keep_fitted_terms(sb::SBBRMI, fitted, new_df)
    kept = sort!(Symbol[key for (key, e) in fitted if e.kind in _SB_ROW_PREPARED_KINDS &&
        haskey(sb.preproc, key) && sb.preproc[key].kind === e.kind])
    isempty(kept) && return sb
    df = _sb_replay_data(sb, new_df, true)
    data, preproc = Dict{Symbol,Any}(sb.data), Dict{Symbol,PreprocEntry}(sb.preproc)
    handled = Set{Symbol}()
    for key in kept
        mark = _sb_unmarked_value(sb, key, sb.data[key])
        isnothing(mark) && continue
        _sb_reprocess_entry!(data, preproc, handled, key, fitted[key], df, true)
        # A held-out outcome keeps its mark over the values it now holds.
        key in sb.held_out && (data[key] = StanBlocks.stan.maybecv(key, data[key]))
    end
    model = _sb_slic(sb.model.model, data, sb.model)
    SBBRMI(sb.parent, model, data, preproc, copy(sb.held_out), sb.bindings, sb.source)
end

# The steps a walk replay appends past the fitted grid (`_sb_rw1`, `_sb_cdar`):
# their count is marked `maybecv`, so StanBlocks draws their innovations in
# generated quantities and the replay keeps the fit's unconstrained
# coordinates; a replay on the fitted grid binds 0, the fit's own program.
function _sb_walk_new_steps!(new_data, handled, keys, n_new::Int, term::Symbol)
    if !haskey(keys, :n_new_steps)
        n_new == 0 || error(
            "sbimpl: reprocess: this `$term` term was built by a BRM that cannot ",
            "forecast steps past its fitted grid (no innovations for appended ",
            "steps); rebuild the SBBRMI with the current BRM and refit.")
        return
    end
    new_data[keys.n_new_steps] = n_new == 0 ? 0 : StanBlocks.stan.maybecv(keys.n_new_steps, n_new)
    push!(handled, keys.n_new_steps)
    nothing
end

# A resample replay naming a `cdar` term's `by` column redraws every level its rows
# name (R), as `resample_groups` redraws the levels of a random-effect grouping: each
# level's whole path, every step of the grid, comes from the fitted law in generated
# quantities (their count `maybecv`-marked), and the fitted levels' coordinates stay
# the fit's. The fitted levels the replay does not name (K) keep their fitted paths,
# and with `C` the level correlation the redrawn innovations are drawn given theirs:
# `v_R = A v_F + Lc u_R` with `A = C[R, K] C[K, K]^{-1}` (zero on redrawn fitted
# levels), `Lc = chol(C[R, R] - A C[K, R])` and `u_R ~ N(0, I)`, the exact
# conditional of the joint stationary walk. A level the fit did not see needs `C`
# over the sorted union of fitted and replay levels, read from the replay's `cor`
# field, whose fitted block must be the fit's `C`. Independent levels (no `cor=`,
# or `cor=I`) have no factors: every redrawn level, seen or not, draws its own
# innovations (`_sb_cdar_iid`), and no `cor` is read.
# Rows index the redrawn levels after the P fitted ones.
function _sb_cdar_redraw!(new_data, handled, e::PreprocEntry, df, step_raw, steps, group_raw)
    k = e.const_.keys
    group_col = e.raw_ref[2]
    haskey(k, :n_new_groups) || error(
        "sbimpl: reprocess: `resample_groups=[:$group_col]` redraws the levels of a ",
        "`cdar(...; by=$group_col)` term, but this term was built by a BRM that cannot ",
        "(no innovations for redrawn levels); rebuild the SBBRMI with the current BRM ",
        "and refit.")
    fitted = e.const_.groups
    redrawn = _brm_cdar_levels(group_raw)
    n_lev = length(redrawn)
    new_data[k.n_new_groups] = n_lev == 0 ? 0 : StanBlocks.stan.maybecv(k.n_new_groups, n_lev)
    push!(handled, k.n_new_groups)
    if haskey(k, :A_new)
        A, Lc = _sb_cdar_redraw_factors(e, df, fitted, redrawn)
        new_data[k.A_new] = A
        new_data[k.L_new] = Lc
        push!(handled, k.A_new, k.L_new)
    end
    step_idx, lev_idx = _brm_cdar_indices(step_raw, steps, group_raw, redrawn;
                                          prefix="sbimpl: reprocess")
    step_idx, lev_idx .+ length(fitted)
end

# A program reads a column of reals as a `vector`, so whole numbers in its new
# rows are reals too.
_sb_as_fitted(column, _fitted) = column
_sb_as_fitted(column::AbstractVector{<:Integer}, ::AbstractVector{<:AbstractFloat}) =
    Float64.(column)

"""
    reprocess(sb::SBBRMI, new_df; freeze_constants=true,
              resample_groups=(), condition_groups=(;), resample_covariates=(),
              held_out=<the fit's hold-outs>) -> SBBRMI

Re-materialise the SBBRMI's Stan data against `new_df`, **re-running** the
Julia-side preprocessing. A direct `sb.model(; age=…)` rebind cannot recompute
`zscale_age`. StanBlocks rejects the update if it would leave a declared
derived column stale. Use `reprocess` to apply the fitted transform. Returns a new
`SBBRMI` that REUSES the already-transpiled Stan model (byte-identical
`stan_code` when shapes are stable) with the new data dict.

With the default replay options, tasks may share a fitted `SBBRMI` or
`GenerativePlan`, replay it on separate frames and call `stan_data` on each
result without a caller lock.
The replay copies the columns it reads from `new_df`, so changing them after
the call does not reach it. Do not change them while the call runs, and treat
the fitted artifact and arrays borrowed from it as read-only. Custom
preprocessing functions and lowering hooks must support concurrent calls and
keep mutable scratch private to the call.

- `freeze_constants=true` (default — prediction / replay): apply the **training**
  constant to `new_df` (z-score with training mean/sd, map factor codes via the
  training level set, rebuild the spline/HSGP basis on the training
  eigenbasis/(mean, L)). This is the operation the downstream PKPD app hand-rolls outside BRM.
- `freeze_constants=false` (fresh-fit semantics): re-derive each constant from
  `new_df`, then apply.
- `condition_groups=(slot=:reading,)` draws a fresh Gaussian intercept for each
  `slot` in the replay, conditional on the observed response `reading`. A
  Normal reading's identity predictor must include the intercept with
  coefficient one; its conditional is Gaussian. A Poisson or NegativeBinomial2
  count reading must have a log link whose predictor includes the intercept
  with coefficient one, directly or through one unit `offset(theta)` of a
  predictor that does; its conditional is log-concave and each level is drawn
  from it exactly by rejection. All readings of a level inform its one shared
  draw. Location, measurement SD and count shape are evaluated at each
  transported draw. Other groups may be selected separately with
  `resample_groups`. The reading may also read one of those, an intercept
  with unit loading whose levels nest `slot`'s (a new `profile` shared by new
  slots): its new levels are then drawn jointly with the slots', each from
  its marginal given every reading of the slots in it (closed form for a
  Normal reading, Gauss–Hermite quadrature of each slot for a count), and
  each slot given it. A slot read in two of its levels is refused when drawn.
  A reading taken somewhere else than its slot carries deviation terms on its
  location, `(0 + near | reading) + (0 + coarse | reading)` with `reading` in
  `resample_groups`. Each slot is then drawn with its readings' deviations
  integrated out, and each deviation given the slot. A deviation level belongs
  to one reading, and with a redrawn profile a slot with a deviated count
  reading has no other reading; both are refused when drawn.
- `resample_groups=()` (default): retain the fitted random-effect coordinates.
  Naming one or more ordinary grouping factors (for example `[:subject]`)
  re-emits the model with cv-contagious sizing for them (the fitted model; with
  `freeze_constants=false`, the formula rebuilt on `new_df`), derives those
  groups' levels from `new_df`, and marks their indices so their standardized
  effects are re-drawn in generated quantities from the fitted covariance.
  A record component's `(1 | parentblock(:p) | entry.subject)` follows
  `:subject` along with the parent model's own subject effects. Select a
  differently named shared field such as `entry.reader` with `:reader`.
  A member's own grouping is selected the same way, by the record field it
  groups by: `hsgp(entry.time; by = entry.time_subject)` (or a member-local
  `(1 | q | entry.site)`) redraws every level the member's replay rows name,
  levels that member was not fitted on included, with `:time_subject`
  (`:site`), from the member's fitted amplitude and length scale (fitted
  covariance). Naming `:subject` alone leaves it fitted.
  Predictor constants remain frozen unless `freeze_constants=false` is also
  requested.
  This changes Stan source by construction; it is the new-population/CV twin
  of the default same-group replay.
  Naming the `by` column of a `cdar(step; by=g, cor=C)` term redraws every
  level of `g` that `new_df` names, a level the fit did not see included: its
  whole path over the step grid (and any appended forecast steps) is drawn in
  generated quantities from the fitted `sigma`, `rho`, given the fitted levels
  `new_df` does not name, which keep their fitted paths (with `C = I` the levels
  are independent). The fitted coordinates stay the fit's. A level the fit did
  not see needs `C` over the sorted union of the fitted and `new_df`'s levels in
  `new_df` (its fitted block equal to the fit's); this needs the default
  `freeze_constants=true`.
- `resample_covariates=()` (default): retain fitted covariate completions.
  Select logical modeled continuous members to redraw all their rows inside
  the emitted program, conditional on retained posterior hyperparameters.
  Selecting a joint member selects its whole block. Dependent modeled
  declarations must be selected together. This opt-in path requires frozen
  training anchors and a conventional non-centered `total_groups=()` fit;
  it composes with `resample_groups` and removes selected missing-cell
  coordinates. Discover members and consumed output roles with
  [`modeled_covariates`](@ref), then use [`transport_draws`](@ref) with the
  actual compiled coordinate names.
- `held_out` (default: what `sb` holds out): the response hold-outs of the
  replay, in the [`SBBRMI`](@ref) `held_out` form. A value replaces `sb`'s
  hold-outs, and `held_out=()` holds nothing out. Every parameter keeps its
  role and coordinates, so the fit's draws replay as before. It composes with
  `resample_groups` and `resample_covariates`.
- A response the fit observed but `new_df` lacks is **predicted given the fit**
  (a forecast): it is held out without values (StanBlocks' `maybecv(:y)`), so
  every parameter stays a parameter, its draw `y_gen` keeps the fit program's
  name and is shaped by the other arguments (`segments` for a ragged response),
  and the program has no `y` input and no `y_likelihood`. Its descriptor offers
  `:predict` and, from StanBlocks 0.2.110, no `:fit`, also while another
  response stays bound. This covers
  top-level, plate-cell and grouped (`y[rows[i]]`) responses, also together
  with `resample_groups` (rows of groups the fit never saw; frozen
  preprocessing). A joint (`MvNormalCholesky`) response, and a forecast
  together with `resample_covariates` or with `resample_groups` under
  `freeze_constants=false` (both rebuild the program from the formula), are
  not supported and error.

Covered: the Julia-side transforms (`zscale`/`standardize`/`center`/`factor`/
`mo`/`s`/`t2`/`gp`/`hsgp`), interval-censored predictor splits,
`protect`/implicit-fn columns (re-materialised on `new_df`), typed `mm(...)`
and ordinary plain/`|ID|` random-effect group
indices, sum-to-zero (`s2z_groups`) blocks (rows re-coded through the fitted
levels, any subset of them; the fitted centering weights kept; frozen only),
`kernel(...)` subject counts and `ragged(x, group)` columns, continuous
× continuous interaction columns, typed observation weights, categorical
outcomes, pass-through raw columns (plain data, `me` obs values, `ar`
time), and data-only model-scope assignments (evaluated again on `new_df`; a
constant one reads keeps its fitted value unless `freeze_constants=false`). A
consumer `_sb_submodel_rhs!` term is called again on `new_df`, and
every data key it writes comes from that call (its scalar keyword columns
follow `freeze_constants`); the call must emit the fitted statements. A
derived non-vector key with no preprocessing record is carried through
when the replay DataFrame supplies its raw column; StanBlocks then retraces the
derived carrier (for example a vector-of-vectors column becomes the ragged
`mem`/`ends` data). Frozen replay errors loudly on an unseen fitted level.
A stratified `gr(g, by=b)` block replays its rows into the fitted levels, each
level in its fitted stratum (a row placing a level in another stratum is
refused); drawing new levels of one (`resample_groups`) is not supported.
"""
function reprocess(sb::SBBRMI, new_df; freeze_constants::Bool=true,
                   resample_groups=(), condition_groups=(;), resample_covariates=(),
                   held_out=sb.held_out)
    replay() = _sb_reprocess(sb, new_df, freeze_constants, resample_groups,
        condition_groups, resample_covariates, held_out)
    # With `freeze_constants=false` the model is one for a new fit.
    freeze_constants ? _brm_with_stan_replay(replay) : replay()
end
function _sb_reprocess(sb::SBBRMI, new_df, freeze_constants::Bool, resample_groups,
        condition_groups, resample_covariates, held_out)
    groups = _sb_resample_group_set(resample_groups)
    condition_groups isa NamedTuple && all(r -> r isa Symbol, condition_groups) ||
        throw(ArgumentError("condition_groups expects a named tuple such as (slot=:reading,)"))
    isempty(intersect(groups, keys(condition_groups))) || throw(ArgumentError(
        "choose either condition_groups or resample_groups for each grouping column"))
    union!(groups, keys(condition_groups))
    group_sources = isempty(groups) ? nothing : Dict{Symbol,Symbol}()
    new_df = _brm_owned_data(new_df)
    new_df = _brm_collection_replay_data(brm_source(sb), new_df; group_sources)
    # A record field a member groups its own effects by (`hsgp(...; by =
    # entry.time_subject)`) is selected by its name, as a `parentblock` margin is.
    members = _sb_member_group_selection(sb.preproc, brm_source(sb), groups)
    isempty(intersect(members.fields, keys(condition_groups))) || throw(ArgumentError(
        "condition_groups names record field(s) " *
        join(("`$f`" for f in sort!(collect(intersect(members.fields, keys(condition_groups))))), ", ") *
        " that a record member groups its own effects by; conditioning a member's " *
        "levels on a reading is not supported. Use resample_groups to draw them."))
    if !isnothing(group_sources) && !isempty(group_sources)
        groups = _sb_member_resample_groups(groups, group_sources, sb.preproc)
    end
    # A field only members group by is not one of the parent's groupings.
    filter!(g -> !(g in members.fields) || _sb_parent_groups_by(sb.preproc, g), groups)
    new_df = _sb_replay_data(sb, new_df, freeze_constants)
    new_df, partial_series = _sb_series_replay_data(sb, new_df, freeze_constants)
    covariates = union(_sb_existing_covariates(sb.preproc),
        _sb_covariate_selection(sb.parent,resample_covariates))
    isempty(covariates) || union!(groups,_sb_covariate_resample_groups(sb.preproc))
    # The covariate re-emission, and a fresh (`freeze_constants=false`) group
    # resample, rebuild the program from the formula on `new_df`; without the
    # response that is the prior program, not a forecast. (A frozen
    # `resample_groups` re-emits the fitted model, so it forecasts.)
    if !isempty(covariates) || (!freeze_constants && !isempty(groups))
        # A covariate selected for `resample_covariates` is re-drawn there.
        absent = sort!([c for k in _sb_absent_responses(sb, new_df)
                        for c in _sb_response_columns(sb, k)
                        if !_brm_df_has_column(new_df, c) && !(c in covariates)])
        how = isempty(covariates) ?
            "`resample_groups` with `freeze_constants=false` rebuilds" :
            "`resample_covariates` re-emits"
        isempty(absent) || error(
            "sbimpl: reprocess: the new data lacks response(s) `", join(absent, "`, `"),
            "`, so this replay would predict them given the fit (a forecast), but ",
            how, " the program from the formula on the new data, which without the ",
            "response is the prior program. A forecast with resampled covariates is ",
            "not supported yet (todo `1fnt1zu`); a forecast with `resample_groups` keeps ",
            "the fitted design (`freeze_constants=true`). Otherwise include the response.")
    end
    isempty(covariates) || isempty(condition_groups) || throw(ArgumentError(
        "combining condition_groups with resample_covariates is not supported"))
    isempty(covariates) || isempty(members.fields) || throw(ArgumentError(
        "sbimpl: reprocess: resample_covariates together with resample_groups naming " *
        "record field(s) " * join(("`$f`" for f in sort!(collect(members.fields))), ", ") *
        " that a record member groups its own effects by is not supported yet."))
    isempty(covariates) || return _sb_reprocess_covariates(
        sb,new_df,covariates,groups,freeze_constants,held_out)
    isempty(groups) && isempty(members.fields) || return _sb_reprocess_resample(
        sb, new_df, groups, freeze_constants, held_out, condition_groups; members)
    # Current kernel(...) emitters record each gathered/index ragged input, but
    # an SBBRMI serialized by the short-lived fail-closed implementation may
    # still lack that provenance. Diagnose such a legacy artifact up front;
    # current models continue into the normal regeneration path below.
    kernel_ragged = sort!(Symbol[k for k in keys(sb.data)
        if k !== _SB_PREPROC_KEY && !haskey(sb.preproc, k) &&
           startswith(String(k), "kernel_") && endswith(String(k), "_ragged")])
    isempty(kernel_ragged) || error(
        "sbimpl: reprocess: this model has kernel(...) `ragged(x, group)` inputs ",
        "$(kernel_ragged) gathered per-group at build time with no preprocessing ",
        "record, so this artifact cannot regenerate them on a new DataFrame. ",
        "Rebuild the SBBRMI once with the current BayesianRegressionModels ",
        "version to enable frozen same-group replay. For genuinely new groups, ",
        "use `generative_plan(plan, new_schedule)` to rebuild from the formula.")
    new_data = Dict{Symbol,Any}()
    new_preproc = Dict{Symbol,PreprocEntry}()
    handled = Set{Symbol}()
    interaction_keys = Set(k for (k, e) in sb.preproc if e.kind === :interaction)
    # A response the new data lacks is predicted given the fit (a forecast,
    # decision `0soyu1b`): its data source is bound to StanBlocks' values-free
    # `maybecv(:y)`, so every parameter it reads stays a parameter, its draw is
    # shaped by the other arguments, and it has no data input or likelihood.
    # The absent responses are read only when some response column is missing.
    absent_responses = Ref{Union{Nothing,Set{Symbol}}}(nothing)
    function is_absent_response(key)
        isnothing(absent_responses[]) &&
            (absent_responses[] = _sb_absent_responses(sb, new_df))
        key in absent_responses[]
    end
    forecast = Set{Symbol}()
    forecast_columns = Set{Symbol}()
    # Check row identity before regenerating inputs. If all censored rows
    # disappeared, explain why the fitted draws cannot be used on these rows.
    for (key, e) in sb.preproc
        e.kind === :latent_rows || continue
        _sb_reprocess_entry!(new_data, new_preproc, handled, key, e, new_df, freeze_constants)
    end
    # 1. Regenerate every independent transform-output key from its preproc
    #    record. Interactions wait until their raw/transformed operands exist.
    for (key, e) in sb.preproc
        e.kind in (:latent_rows, :interaction, :submodel_hook, :cell_formulas, :collection_cells, :brm_component,
            :component_cell) && continue
        _sb_reads_level_codes(e) && continue
        # A joint response's emission reads its rows through its own density,
        # which a values-free mark cannot stand in for.
        if e.kind in (:joint_response, :joint_missing_response)
            outcomes = Tuple(e.raw_ref)
            lacking = [c for c in outcomes if !_brm_df_has_column(new_df, c)]
            isempty(lacking) || error(
                "sbimpl: reprocess: the new data lacks column(s) `", join(lacking, "`, `"),
                "` of the joint response `", join(outcomes, "`, `"), "`. A forecast of a ",
                "joint response is not supported yet (todo `1fnt1zu`); include its outcome columns.")
        end
        # A gathered or recoded response can lack its raw column too. Keep
        # its fitted record (including ordinal levels), so a later replay can
        # restore response values using the same preprocessing contract.
        columns = _sb_response_columns(sb, key)
        if !isnothing(columns) && any(c -> !_brm_df_has_column(new_df, c), columns) &&
           is_absent_response(key)
            new_data[key] = StanBlocks.stan.maybecv(key)
            new_preproc[key] = e
            push!(handled, key)
            push!(forecast, key)
            union!(forecast_columns, columns)
            continue
        end
        _sb_reprocess_entry!(new_data, new_preproc, handled, key, e, new_df, freeze_constants)
    end
    # Cell formulas read the ragged inputs regenerated above, and retain the
    # field fitted to each semantic cell label.
    for (key, e) in sb.preproc
        if e.kind === :collection_cells
            _sb_replay_collection_cells!(new_data, new_preproc, handled, key, e, new_df,
                freeze_constants; source=brm_source(sb))
            continue
        end
        e.kind === :cell_formulas || continue
        _sb_replay_cell_formulas!(new_data, new_preproc, handled, key, e, new_df, freeze_constants)
    end
    # 1a. A `by=` HSGP projection reads the level codes step 1 regenerated.
    for (key, e) in sb.preproc
        _sb_reads_level_codes(e) || continue
        _sb_reprocess_entry!(new_data, new_preproc, handled, key, e, new_df, freeze_constants)
    end
    # 1b. Re-invoke each consumer `_sb_submodel_rhs!` term on the new frame; it
    #     re-derives every key it wrote, reading constants regenerated in step 1.
    for (key, e) in sb.preproc
        if e.kind === :brm_component
            _sb_replay_component!(new_data, new_preproc, handled, key, e, sb,
                                  new_df, freeze_constants)
            continue
        end
        if e.kind === :component_cell
            _sb_replay_component_cell!(new_data, new_preproc, handled, key, e, sb,
                                       new_df, freeze_constants)
            continue
        end
        e.kind === :submodel_hook || continue
        _sb_reprocess_submodel_hook!(new_data, new_preproc, handled, key, e, sb,
                                     new_df, freeze_constants)
    end
    # 2. Account for every remaining old data key: pass-through raw columns, or
    #    frozen structural scalars; ERROR on any unaccounted derived structure.
    masked = _sb_reprocess_masked_axes(sb, new_df)
    for (k, stored) in sb.data
        v = _sb_unmarked_value(sb, k, stored)
        k in handled && continue
        k in interaction_keys && continue
        has_column = _brm_df_has_column(new_df, k)
        # The raw column of a gathered response predicted given the fit, or
        # of a series that continues from its observed entries: the program
        # reads only the gathered key step 1 marked or gathered.
        k in forecast_columns && !has_column && continue
        k in partial_series && continue
        if isnothing(v) || (!has_column && !(v isa Number) && is_absent_response(k))
            # A forecast replay's response (`nothing`: its values-free mark), or
            # a response the new data lacks: replay the frame's own values, or
            # predict it given the fit. A scalar response keeps the scalar rule.
            if has_column
                new_data[k] = _brm_df_column(new_df, k)
            else
                new_data[k] = StanBlocks.stan.maybecv(k)
                push!(forecast, k)
            end
        elseif v isa AbstractVector
            if has_column
                # pass-through (plain / me obs / ar time)
                column = _sb_as_fitted(_brm_df_column(new_df, k), v)
                new_data[k] = haskey(masked, k) ? _brm_axis_values(
                    column, masked[k], "sbimpl: reprocess: data column `$k`") : column
            else
                _brm_raise_replay_failure(new_df, k)
                error(
                    "sbimpl: reprocess: data key `$k` is a derived vector with no ",
                    "preprocessing record and is not a column of the new DataFrame. ",
                    "reprocess covers the Julia-side predictor transforms ",
                    "(zscale/standardize/center/factor/mo/s/t2/gp/hsgp), protect/implicit-fn ",
                    "columns, typed `mm(...)`, plain random-effects group indices, ",
                    "kernel ragged inputs, keys a custom `_sb_submodel_rhs!` term ",
                    "writes (re-derived by calling it again; an SBBRMI built by a BRM ",
                    "that did not record those calls must be rebuilt once), and ",
                    "pass-through raw columns. A key BRM ",
                    "cannot re-derive — a kernel(...) cell capture or a column your own ",
                    "preprocessing computes outside BRM (e.g. a per-subject index) — is ",
                    "CARRIED THROUGH when you include it, recomputed for the replay ",
                    "design, as a column `$k` of the new DataFrame; the emitted Stan ",
                    "program is then byte-identical. Otherwise rebuild the SBBRMI from ",
                    "the new DataFrame instead.")
            end
        elseif v isa Number || v isa AbstractString || v isa Bool
            # A scalar keeps its fitted value (a structural scalar, a formula
            # literal such as me `sd_<x>`, or a scalar field of the data);
            # fresh-fit replay takes a scalar field the new data supplies.
            new_data[k] = !freeze_constants && has_column ? _brm_df_column(new_df, k) : v
        else
            if has_column
                # Externally derived non-vector data (StanBlocks' ragged
                # `NamedTuple` carrier is the important case). Give the SLIC
                # retrace the replay design's raw column; it re-makes the
                # structured carrier, exactly as at the original emission. A record
                # or a tuple is read as at the build.
                new_data[k] = _sb_replayed_record(k, _brm_df_column(new_df, k), v)
            else
                error(
                    "sbimpl: reprocess: data key `$k` (::$(typeof(v))) is a derived ",
                    "structure with no preprocessing record and is not a column of ",
                    "the new DataFrame. Include the recomputed raw column `$k` in ",
                    "`new_df` — for a ragged carrier, a per-group vector of vectors, ",
                    "not its `mem`/`ends` form — or rebuild the SBBRMI instead.")
            end
        end
    end
    # 3. Derived interactions depend on operands regenerated in steps 1-2, and a
    #    product inside a product (`x & z & g`) on the inner one.
    for key in _sb_interaction_order(sb.preproc)
        _sb_reprocess_entry!(new_data, new_preproc, handled, key, sb.preproc[key], new_df,
            freeze_constants)
    end
    freeze_constants || _sb_check_refit_names(sb, new_data, new_df)
    # The cell recipes above use raw labels/coordinates to regenerate their
    # numeric inputs. StanBlocks types every data key, including unused ones.
    _sb_prune_prepared_inputs!(new_data, new_preproc, sb.model.model.args)
    bound = _sb_replay_preproc(new_preproc, sb, new_df, freeze_constants, forecast_columns)
    new_model = _sb_slic(sb.model.model, new_data, sb.model)
    replay = SBBRMI(sb.parent, new_model, new_data, bound, forecast, sb.bindings,
                    sb.source)
    # Rebinding rows of a conditional replay preserves its generated intercepts
    # and the population redraws with which they were originally emitted.
    redraw_groups = nothing
    for binding in values(sb.bindings)
        haskey(binding, :condition_response) || continue
        redraw_groups = binding.redraw_groups
        binding.condition_response in forecast && _condition_error(binding.logical,
            binding.condition_response, "the replay must supply its historical measurement")
    end
    replay = _sb_apply_held_out(replay, held_out; cover_all=true, prefix="sbimpl: reprocess")
    isnothing(redraw_groups) ? replay : _sb_mark_resample_groups(replay, Set(redraw_groups))
end

# A custom `@lpxf`/`@deffun` family on an unbound LHS (`cases ~ nb_cases(...)`
# with the response column omitted). The FITTED spelling of the same statement
# lowers through the generic likelihood fallback, so the unconditioned
# spelling emits the identical statement with prior-arg lowering, and
# StanBlocks forward-simulates the LHS via the family's `_rng` companion.
# Detection is SLIC's own sampling dispatch (`_brm_stan_observation_family`).
# Return `true` to claim the binding, `false` to fall through.
function _sb_emit_custom_family_prior!(stmts, target, f, rhs_e)
    f isa Function && _brm_stan_observation_family(f) || return false
    call = Expr(:call, nameof(f), map(_sb_prior_arg, getargs(rhs_e))...)
    kwargs = getkwargs(rhs_e)
    isempty(kwargs) || insert!(call.args, 2, Expr(:parameters,
        (Expr(:kw, k, _sb_prior_arg(v)) for (k, v) in pairs(kwargs))...))
    push!(stmts, Expr(:call, :~, target, call))
    true
end

# Mathematical truncation retains its normalizing mass. Unlike declaration
# keywords on an ordinary prior, its bounds are arguments of the density and
# RNG themselves; composition therefore also keeps their dependency edges.
function _sb_emit_prior!(stmts, target, ::typeof(truncated), op)
    spec = _brm_response_modifier_plan(op; prefix="sbimpl prior")
    base = _as_expr_column(spec.base)
    isnothing(base) && error("sbimpl: a truncated prior requires a distribution call")
    _brm_distribution_shape(base) == (Distributions.Univariate, Distributions.Continuous) ||
        error("sbimpl: a sampled truncated prior requires a continuous scalar value")
    translated = Any[]
    _sb_emit_prior!(translated, target, getf(base), base) || error(
        "sbimpl: truncated prior base `$(getf(base))` has no Stan translation")
    rhs = only(translated).args[3]
    any(arg -> Meta.isexpr(arg, :parameters), rhs.args[2:end]) && error(
        "sbimpl: compose truncated distributions before adding declaration bounds")
    # A family neither StanBlocks nor BRM owns is the caller's: it keeps its
    # name, which resolves where the statement is traced, or in the model's
    # module when a BRM-owned submodel or a generated family takes it
    # (`_sb_caller_prior_call`).
    token = rhs.args[1]
    family = !(token isa Symbol) ? token :
        _sb_is_slic_builtin(token) ? getfield(StanBlocks.stan.builtin, token) :
        token in _sb_own_names() ? getfield(@__MODULE__, token) : token
    lower = isnothing(spec.lower) ? nothing : _sb_effect_prior_arg(spec.lower)
    upper = isnothing(spec.upper) ? nothing : _sb_effect_prior_arg(spec.upper)
    lower, upper = _sb_open_bounds(lower, upper)
    isnothing(lower) && isnothing(upper) &&
        return (push!(stmts, only(translated)); true)
    producer, arguments = if isnothing(lower)
        StanBlocks.upper_conditioning, (family, upper, rhs.args[2:end]...)
    elseif isnothing(upper)
        StanBlocks.lower_conditioning, (family, lower, rhs.args[2:end]...)
    else
        StanBlocks.conditioning, (family, lower, upper, rhs.args[2:end]...)
    end
    bounds = (; (key => value for (key, value) in ((:lower, lower), (:upper, upper))
                  if !isnothing(value))...)
    call = Expr(:call, producer,
        _sb_prior_bound_keywords(target, truncated, bounds), arguments...)
    push!(stmts, Expr(:call, :~, target, call))
    true
end

# A prior's bounds restrict its declaration and keep the family's plain kernel
# (user pick 0q18o98). StanBlocks reads `family(args...; lower, upper)` at a
# sampling site as truncation, normalized whenever a bound or argument reads a
# parameter; `restricted(family, args...; lower, upper)` is the plain kernel.
# Applied once a site has assembled every keyword of `stmt`. A `truncated` prior
# keeps its normalized conditioning call, unless the declaration cuts it again
# (`_sb_restricted_truncation`). A value family keeps the keywords.
function _sb_restricted_prior!(stmt)
    rhs = stmt.args[3]
    Meta.isexpr(rhs, :call) || return stmt
    i = findfirst(a -> Meta.isexpr(a, :parameters), rhs.args)
    isnothing(i) && return stmt
    any(kw -> Meta.isexpr(kw, :kw) && kw.args[1] in (:lower, :upper), rhs.args[i].args) ||
        return stmt
    family = rhs.args[1]
    family isa StanBlocks.ValueFamily && return stmt
    family in (StanBlocks.lower_conditioning, StanBlocks.upper_conditioning,
               StanBlocks.conditioning) && return _sb_restricted_truncation(stmt, i)
    stmt.args[3] = Expr(:call, StanBlocks.restricted, rhs.args[i], family,
                        (a for (j, a) in enumerate(rhs.args) if j > 1 && j != i)...)
    stmt
end

# A scale is above zero, so `truncated(Normal(m, 1); upper=2)` on one is cut a
# second time, at zero. The fitted density keeps the law's own normalization.
# StanBlocks draws a `truncated` law by the law's bounds alone, so a prior draw
# could be negative, and `m` would lose the weight that the missing mass gives it.
# The call therefore becomes a family with the law's density that draws within the
# declared bounds, `restricted` to them, as a vector of scales has
# (`_sb_vector_prior_call`).
function _sb_restricted_truncation(stmt, i)
    rhs = stmt.args[3]
    producer = rhs.args[1]
    operands = Any[a for (j, a) in enumerate(rhs.args) if j > 1 && j != i]
    sides = producer === StanBlocks.lower_conditioning ? (:lower,) :
        producer === StanBlocks.upper_conditioning ? (:upper,) : (:lower, :upper)
    law = Dict{Symbol,Any}(side => operands[1 + j] for (j, side) in enumerate(sides))
    declared = Dict{Symbol,Any}(kw.args[1] => kw.args[2] for kw in rhs.args[i].args
        if Meta.isexpr(kw, :kw) && kw.args[1] in (:lower, :upper))
    # A side that the law's own bound or its family's support already ends is not
    # cut: `truncated(LogNormal(m, 1); upper=2)` has no values below zero.
    support = first(operands) isa Function ? StanBlocks.autokwargs(
        StanBlocks.CanonicalExpr(first(operands), operands[2+length(sides):end]...)) : (;)
    ended(side, bound) = isequal(get(law, side, nothing), bound) ||
        (bound isa Real && get(support, side, nothing) isa Real &&
            (side === :lower ? support.lower >= bound : support.upper <= bound)) ||
        # The larger of two lower bounds cuts nothing where neither does.
        Meta.isexpr(bound, :call) && first(bound.args) === (side === :lower ? :fmax : :fmin) &&
            all(part -> ended(side, part), bound.args[2:end])
    all(((side, bound),) -> ended(side, bound), declared) && return stmt
    vector = Meta.isexpr(stmt.args[2], :(::), 2) && Meta.isexpr(stmt.args[2].args[2], :ref) ||
        any(kw -> Meta.isexpr(kw, :kw) && first(kw.args) === :n, rhs.args[i].args)
    # A declared bound that is neither a number nor the law's own is one more argument.
    extra = Any[]
    ends = map(sort!(collect(declared); by=first)) do (side, bound)
        side => bound isa Real ? Float64(bound) :
            isequal(get(law, side, nothing), bound) ? Symbol(:law_, side) :
            (push!(extra, bound); Symbol(:declared_, side))
    end
    family = _sb_restricted_truncation_family(nameof(producer),
        length(operands) - 1 - length(sides), vector; ends...)
    stmt.args[3] = Expr(:call, StanBlocks.restricted, rhs.args[i], family, operands..., extra...)
    stmt
end

# The generated families by the call that makes them, and that call for each.
const _SB_RESTRICTED_TRUNCATIONS = Dict{Tuple,StanBlocks.ValueFamily}()
const _SB_RESTRICTED_TRUNCATION_CALLS = IdDict{StanBlocks.ValueFamily,Tuple}()
_sb_restricted_truncation_call(@nospecialize(_family)) = nothing
_sb_restricted_truncation_call(family::StanBlocks.ValueFamily) = lock(_SB_GEN_LOCK) do
    get(_SB_RESTRICTED_TRUNCATION_CALLS, family, nothing)
end

# The family with the density of the law that `producer` makes from a family with
# `nargs` arguments, and draws between `lower` and `upper`. Each of these is a
# number, the law's own bound `:law_lower` or `:law_upper`, or `:declared_lower` or
# `:declared_upper` for an argument that follows the law's. `vector`: the prior is of
# one value per axis, whose bounds and arguments may be one number or one per axis.
# A printed model names the family by this call (`_sb_display_name`).
function _sb_restricted_truncation_family(producer::Symbol, nargs::Integer, vector::Bool; bounds_drawn...)
    ends = Dict{Symbol,Any}(side => bound isa Real ? Float64(bound) : bound
        for (side, bound) in bounds_drawn)
    sides = producer === :lower_conditioning ? (:lower,) :
        producer === :upper_conditioning ? (:upper,) : (:lower, :upper)
    names = [Symbol(:arg_, j) for j in 1:nargs]
    bounds = Dict{Symbol,Any}(side => Symbol(:law_, side) for side in sides)
    extra = Symbol[ends[side] for side in (:lower, :upper)
        if get(ends, side, nothing) === Symbol(:declared_, side)]
    moving = any(bound -> bound isa Symbol, values(ends))
    key = (producer, nargs, vector, sort!(collect(ends); by=first)...)
    lock(_SB_GEN_LOCK) do
        get!(_SB_RESTRICTED_TRUNCATIONS, key) do
            stem = Symbol(:brm_restricted_truncation_, _sb_stable_fingerprint(
                repr(key)))
            typed(name) = vector ? name : :($name::real)
            formals = Any[:family, (typed(bounds[side]) for side in sides)...,
                map(typed, names)..., map(typed, extra)...]
            selected = Any[:family, (bounds[side] for side in sides)..., names...]
            density(suffix) = Expr(:call, Symbol(producer, suffix), :x, selected...)
            cut = !haskey(ends, :lower) ? :upper_conditioning :
                !haskey(ends, :upper) ? :lower_conditioning : :conditioning
            drawn = Any[:family, (ends[side] for side in (:lower, :upper) if haskey(ends, side))...,
                names...]
            draw = vector ?
                Expr(:call, :jbroadcasted, Symbol(cut, :_cell_rng), :(rep_vector(0.0, n)), drawn...) :
                Expr(:call, getfield(StanBlocks, Symbol(cut, :_rng)), drawn...)
            x, value, sized = vector ? (:(x::vector[n]), :(vector[n]), (:(vector[n]),)) :
                (:(x::real), :real, ())
            definition(suffix, x, body, type=:real) = _sb_anchor_slic_macrocalls!(
                :($(Symbol(stem, suffix))($(x...), $(formals...))::$type = $body))
            # StanBlocks cuts a draw at a bound that is not a number once more, which
            # needs the law's tail probabilities. The draw is inside it already.
            tails = moving ? _sb_truncation_tails(sides, bounds, names) : nothing
            draws = Any[definition(:_rng, sized, draw, value)]
            # It then draws the values of a vector one by one.
            vector && moving && push!(draws, _sb_anchor_slic_macrocalls!(
                :($(Symbol(stem, :_rng))(family, $((:($name::real) for name in formals[2:end])...))::real =
                    $(Expr(:call, getfield(StanBlocks, Symbol(cut, :_rng)), drawn...)))))
            generated = StanBlocks.ValueFamily(stem, :lpdf, definition(:_lpdf, (x,), density(:_lpdf)),
                definition(:_lpdfs, (x,), density(vector ? :_lpdfs : :_lpdf), value),
                draws, @__MODULE__;
                support=(; (side => ends[side] for side in (:lower, :upper)
                    if get(ends, side, nothing) isa Real)...),
                (moving ? (; lcdf=definition(:_lcdf, (:(x::real),), tails.lcdf),
                    lccdf=definition(:_lccdf, (:(x::real),), tails.lccdf)) : (;))...)
            _SB_RESTRICTED_TRUNCATION_CALLS[generated] = key
            generated
        end
    end
end

# The log probabilities below and above `x` of a law cut at `bounds`, for `x`
# between them.
function _sb_truncation_tails(sides, bounds, names)
    below(x) = :(logcdf(family, $x, $(names...)))
    above(x) = :(logccdf(family, $x, $(names...)))
    sides == (:lower,) && return (;
        lcdf=:(log1m_exp($(above(:x)) - $(above(bounds[:lower])))),
        lccdf=:($(above(:x)) - $(above(bounds[:lower]))))
    sides == (:upper,) && return (;
        lcdf=:($(below(:x)) - $(below(bounds[:upper]))),
        lccdf=:(log1m_exp($(below(:x)) - $(below(bounds[:upper])))))
    mass = :(log_diff_exp($(below(bounds[:upper])), $(below(bounds[:lower]))))
    (; lcdf=:(log_diff_exp($(below(:x)), $(below(bounds[:lower]))) - $mass),
        lccdf=:(log_diff_exp($(below(bounds[:upper])), $(below(:x))) - $mass))
end

# `mod` is the SBBRMI caller's module: the correlated-draws generics are
# BRM-owned, so their `base.mod` cannot see consumer-defined custom families.
_sb_generic_ranef_submodel(priors, centered::Bool; mod::Module=@__MODULE__) =
    _sb_generic_ranef_submodel(priors,
        centered ? ranef_correlated_draws_centered_generic : ranef_correlated_draws_generic;
        mod)

function _sb_generic_ranef_submodel(priors, base::StanBlocks.SlicModel;
                                    mod::Module=@__MODULE__)
    resolved = map(priors) do prior
        isnothing(prior) ? ExprColumn(Normal) : prior
    end
    _sb_vector_positive_priors(base, :tau, resolved; mod)
end

# A stratified bucket that `sd(...)` / `cor(...)` statements configure (family
# `ranef_correlated_by_draws_generic`): `ranef_correlated_by_draws` with every
# stratum's correlation factor `LKJ(lkj_eta)` and every stratum's `tau` taking
# the margins' scale priors (`nothing` is the default half-normal margin), so
# its coordinates are the unconfigured block's. `Base.merge` replaces top-level
# statements only, so the two stratum plate cells are rewritten here; the
# returned `(; model, inputs)` is `_sb_merge_bound_vector_prior`'s.
function _sb_stratified_ranef_submodel(priors; mod::Module=@__MODULE__)
    base = ranef_correlated_by_draws
    declaration = :(tau::vector[n_terms])
    # The statement sits in a plate cell, which cannot hold StanBlocks' `vcat`
    # prior family yet (StanBlocks snag `a-vcat-prior-fam-4a4fae26`).
    prior = _sb_vector_prior_statement(declaration, :tau, priors, :n_terms;
                                       positive=true, mod, scope=base.mod,
                                       declaration, vcat=false)
    body = deepcopy(base.model)
    law = _sb_plate_cell_law(body, :L_s, :L)
    law.args[3] = :(lkj_corr_cholesky(lkj_eta))
    law = _sb_plate_cell_law(body, :tau_s, :tau)
    law.args[2] = prior.statement.args[2]
    law.args[3] = _sb_bind_vector_prior_inputs(prior.statement.args[3], prior.dependencies)
    (; model=_sb_slic(body, base.data, base),
       inputs=[_sb_term_prior_input(d) => d for d in prior.dependencies])
end

# A declared matrix (snag `hidden-markov-ob-6b35403a`):
#
#   W[1:m, 1:n] .~ Normal.(0.0, s)          -> W::matrix[W_m, W_n] ~ normal(0.0, s)
#   eachrow(G[1:m, 1:n]) .~ Dirichlet(n, a)  -> G_rows::simplex[G_m, G_n] ~ dirichlet(G_rows_alpha)
#                                               G = brm_rows_matrix(G_rows)
#   eachcol(G[1:m, 1:n]) .~ Dirichlet(m, a)  -> G_cols::simplex[G_n, G_m] ~ dirichlet(G_cols_alpha)
#                                               G = brm_cols_matrix(G_cols)
#
# The extents are evaluated from literals and data when the model is built and
# shipped as data `<G>_m`, `<G>_n`. An elementwise law goes through the scalar
# prior seam, so bounds and wrappers keep their scalar meaning, and StanBlocks
# observes a matrix elementwise. Simplex slices are Stan's array of simplexes
# under the Dirichlet seam, read as one matrix.
StanBlocks.@deffun begin
    "The matrix whose rows are the vectors `rows`."
    brm_rows_matrix(rows::vector[brm_m, brm_n])::matrix[brm_m, brm_n] = begin
        brm_result::matrix[brm_m, brm_n]
        for brm_i in 1:brm_m
            brm_result[brm_i, :] = rows[brm_i]'
        end
        return brm_result
    end
    "The matrix whose columns are the vectors `cols`."
    brm_cols_matrix(cols::vector[brm_n, brm_m])::matrix[brm_m, brm_n] = begin
        brm_result::matrix[brm_m, brm_n]
        for brm_j in 1:brm_n
            brm_result[:, brm_j] = cols[brm_j]
        end
        return brm_result
    end
end

StanBlocks.@deffun begin
    brm_joint_mean_rows(value::real, rows::int)::vector[rows] = rep_vector(value, rows)
    brm_joint_mean_rows(value::vector[n], rows::int)::vector[n] = begin
        @stan_assert n == rows
        value
    end
end

# Integer sibling of `brm_joint_mean_rows` for mixture trial counts: broadcast
# a scalar count to the response row axis, or pass a per-row count vector
# through with a row-count assertion. A loop rather than `rep_array`, whose
# integer overload is not established in StanBlocks' tracer.
StanBlocks.@deffun begin
    brm_mixture_rows_int(value::int, rows::int)::int[rows] = begin
        out::int[rows]
        for i in 1:rows
            out[i] = value
        end
        out
    end
    brm_mixture_rows_int(value::int[n], rows::int)::int[n] = begin
        @stan_assert n == rows
        value
    end
end

function _sb_sampling!(stmts, data, key, lhs::JointResponseColumn, rhs;
                       id_lookup=_sb_empty_id_lookup(), kwargs...)
    fresh = get(data,_SB_FRESH_COVARIATES_KEY,Set{Symbol}())
    any(in(fresh),joint_response_names(lhs)) && return _sb_emit_fresh_joint!(stmts,data,key,lhs,rhs)
    rhs isa ExprColumn && getf(rhs) === MvNormalCholesky || error(
        "sbimpl: vector response $(collect(joint_response_names(lhs))) supports " *
        "the explicit joint family `MvNormalCholesky(means, factor)`; got " *
        "$(rhs isa ExprColumn ? getf(rhs) : typeof(rhs))")
    isempty(getkwargs(rhs)) || error(
        "sbimpl: `MvNormalCholesky` accepts no keywords")
    args = getargs(rhs)
    length(args) == 2 || error(
        "sbimpl: `MvNormalCholesky(means, factor)` needs exactly two arguments")
    means, factor = args
    means isa AbstractVector || error(
        "sbimpl: `MvNormalCholesky` means must use vector syntax " *
        "`[mu1, mu2, ...]`, got $(typeof(means))")

    outcomes = joint_response_names(lhs)
    K = length(outcomes)
    length(means) == K || error(
        "sbimpl: joint response $(collect(outcomes)) has $K outcomes but " *
        "`MvNormalCholesky` received $(length(means)) means")
    data_key = _joint_response_data_key(lhs)
    n_key = _joint_response_n_key(lhs)
    observed = get(data, data_key, nothing)
    observed isa AbstractVector{<:AbstractVector{<:Real}} || error(
        "sbimpl: internal joint-response data `$data_key` was not packed " *
        "as one ordered vector per aligned row")
    all(row -> length(row) == K, observed) || error(
        "sbimpl: internal joint-response data `$data_key` has a row whose " *
        "outcome width differs from $K")
    nobs = length(observed)
    get(data, n_key, nothing) == nobs || error(
        "sbimpl: internal joint-response row count `$n_key` disagrees with data")

    factor_name = _sb_joint_factor_reference(key, factor, K)
    mean_specs = ntuple(i -> _sb_joint_mean_reference(
        key, outcomes[i], means[i], data, nobs), K)
    mean_exprs = map(spec -> spec.expression, mean_specs)
    mean_sources = Tuple(unique!(Symbol[
        source for spec in mean_specs for source in spec.sources]))

    # Record one row-grouped observation input with all source columns in stable
    # formula order. Replay regenerates the row vectors and their row count.
    provenance = (; n_key, outcomes, mean_sources)
    if lhs.impute
        plan = _brm_joint_missing_plan(lhs; prefix="sbimpl")
        obs_key, jobs_key, jmis_key = Symbol(key, :_obs), Symbol(key, :_Jobs), Symbol(key, :_Jmis)
        data[obs_key], data[jobs_key], data[jmis_key] =
            plan.observed_values, plan.observed_indices, plan.missing_indices
        push!(stmts, Expr(:call, :~, key,
            Expr(:call, _sb_joint_completion, Expr(:parameters,
                Expr(:kw, :y_obs, obs_key), Expr(:kw, :Jobs, jobs_key),
                Expr(:kw, :Jmis, jmis_key)))))
        provenance = merge(provenance, (; obs_key, jobs_key, jmis_key, completion_key=key,
            nobs, missing_indices=copy(plan.missing_indices)))
    end
    _sb_record_preproc!(data, data_key, PreprocEntry(
        lhs.impute ? :joint_missing_response : :joint_response,
        provenance, outcomes, true))

    # Build a row-grouped mean collection first, then apply the likelihood at
    # top level. StanBlocks' ragged-observation path owns the full observation
    # triad: a model density, a flat predictive draw with row segments, and one
    # aggregate pointwise likelihood scalar per row. A dense observation slice
    # inside `plate` is intentionally predictive-only under its general contract.
    mean_key = Symbol(key, :_means)
    _sb_emit_joint_rows!(stmts, mean_key, data_key, n_key, mean_exprs; stem=key)
    if lhs.impute
        completed_key = Symbol(key, :_completed)
        completed_exprs = ntuple(i -> Expr(:call, :brm_joint_column, key, i, K, n_key), K)
        _sb_emit_joint_rows!(stmts, completed_key, data_key, n_key, completed_exprs)
        push!(stmts, Expr(:call, :~, data_key,
            Expr(:call, :brm_joint_observed, completed_key, mean_key, factor_name)))
    else
        push!(stmts, Expr(:call, :~, data_key,
            Expr(:call, :multi_normal_cholesky, mean_key, factor_name)))
    end
    nothing
end

# `mi` changes observation structure, not the distribution vocabulary. Reuse
# the ordinary Julia-to-Stan constructor translation, then rewrite its argument
# references once at construction for the observed/missing row sets.
function _sb_emit_mi!(stmts, data, key, lhs::ExprColumn, rhs)
    plan = _brm_missing_response_plan(lhs; prefix="sbimpl")
    isnothing(plan) && error("sbimpl: internal `mi(...)` response was not planned")
    inner_name = plan.source
    inner_name in get(data,_SB_FRESH_COVARIATES_KEY,Set{Symbol}()) &&
        return _sb_emit_fresh_scalar!(stmts,data,key,plan,rhs)
    rhs_e = _as_expr_column(rhs)
    isnothing(rhs_e) && error(
        "sbimpl: `mi($inner_name)` requires a distribution call")
    bounded = _brm_lower_parts(rhs_e)
    bounded === nothing || return _sb_emit_lower_mi!(stmts, data, plan, bounded)
    _brm_distribution_shape(rhs_e) == (Univariate, Continuous) || error(
        "sbimpl: `mi($inner_name)` needs an elementwise continuous distribution; " *
        "Stan cannot sample discrete missing values or split a joint density")
    isempty(getkwargs(rhs_e)) || error(
        "sbimpl: `mi($inner_name)` distribution keywords require an explicit " *
        "observation-wrapper lowering")
    translated = Any[]
    _sb_likelihood!(translated, :y_obs, rhs_e, data)
    length(translated) == 1 || error(
        "sbimpl: `mi($inner_name)` requires one elementwise sampling expression")
    sampling = only(translated)
    Meta.isexpr(sampling, :call) && sampling.args[1] in ((~), :~) || error(
            "sbimpl: `mi($inner_name)` requires an elementwise sampling expression")
    call = sampling.args[3]
    Meta.isexpr(call, :call) || error(
        "sbimpl: `mi($inner_name)` cannot split a joint or structured likelihood")
    stan_name = first(call.args)
    lowered = Tuple(call.args[2:end])
    arg_names = ntuple(i -> Symbol(:mi_arg_, i), length(lowered))
    sliced(indices) = Expr(:call, stan_name,
        (Expr(:call, :maybe_index, arg, indices) for arg in arg_names)...)
    # `mi(x)::shares(total, rows)` with a group that has missing entries
    # (cell_total_coordinates.jl): those entries are its residual times shares.
    grouped = _brm_mi_grouped(plan.totals)
    grouped && _brm_check_shares_family(getf(rhs_e), :(mi($inner_name)))
    grouped && _brm_validate_positive_residuals(plan)
    submodel = grouped ?
        Base.merge(_sb_mi_shares_response,
            Expr(:call, :~, :y_free, sliced(:Jfree)),
            Expr(:call, :~, :residuals, Expr(:call, brm_group_residuals, :y_shares,
                _sb_stan_family(stan_name), :ends, :Jgrp,
                (Expr(:call, :maybe_index, arg, :Jgrp) for arg in arg_names)...)),
            Expr(:call, :~, :y_obs, sliced(:Jobs))) :
        Base.merge(_sb_mi_response,
            Expr(:call, :~, :y_mis, sliced(:Jmis)),
            Expr(:call, :~, :y_obs, sliced(:Jobs)))

    obs_key = Symbol(inner_name, :_obs)
    Jobs_key = Symbol(:Jobs_, inner_name)
    Jmis_key = Symbol(:Jmis_, inner_name)
    data[obs_key] = plan.observed_values
    data[Jobs_key] = plan.observed_indices
    data[Jmis_key] = plan.missing_indices
    totals_keys = grouped ? _sb_bind_mi_totals!(data, inner_name, plan) : nothing
    _sb_record_preproc!(data, obs_key, _sb_missing_preproc(plan, Jobs_key, Jmis_key))
    call_kwargs = Expr(:parameters,
        Expr(:kw, :y_obs, obs_key),
        Expr(:kw, :Jobs, Jobs_key),
        Expr(:kw, :Jmis, Jmis_key),
        (grouped ? (Expr(:kw, :Jfree, totals_keys.free), Expr(:kw, :Jgrp, totals_keys.grouped),
            Expr(:kw, :ends, totals_keys.ends), Expr(:kw, :residuals, totals_keys.residuals)) : ())...,
        (Expr(:kw, arg, value) for (arg, value) in zip(arg_names, lowered))...)
    push!(stmts, Expr(:call, :~, inner_name,
                     Expr(:call, submodel, call_kwargs)))
end

# `matern`: the Matérn spectral density of smoothness `nu` (an input) in place
# of the squared-exponential one, as `_sb_hsgp_matern_spectrum`; `kernel`: the
# one a data code selects (inputs `kernel` and `nu`), as `_sb_hsgp_kernel_spectrum`.
function _sb_hsgp_by_hyper_model(term_overrides, t, rho_plan, sigma_plan,
                                 level=nothing; matern::Bool=false, kernel::Bool=false)
    body = Any[:(level_order = sort_indices_asc(group_idx)),
               :(PHI_by_level = PHI[level_order, :]),
               :(level_sorted = group_idx[level_order])]
    _sb_hyper_param_stmts!(body, :length_scale, rho_plan)
    _sb_hyper_param_stmts!(body, :sd, sigma_plan)
    push!(body, kernel ?
        :(sqrt_spd = brm_hsgp_kernel_by_hyper_sqrt_spd(
            omega2, rho_vec, sigma_vec, rho_lower, kernel, nu)) : matern ?
        :(sqrt_spd = brm_hsgp_matern_by_hyper_sqrt_spd(
            omega2, rho_vec, sigma_vec, rho_lower, nu)) :
        :(sqrt_spd = brm_hsgp_by_hyper_sqrt_spd(
            omega2, rho_vec, sigma_vec, rho_lower)))
    _sb_hsgp_hyper_level_inputs!(body, level)
    # As `_sb_hsgp_by`: the spectral weights scale the groups x basis weights,
    # here one row of spectral weights per group.
    push!(body, :(beta_scaled = beta .* sqrt_spd),
        :(return brm_hsgp_by_level_rows(
            PHI_by_level, beta_scaled, level_order, level_sorted)))
    base = _sb_hsgp_hyper_levels(
        _sb_assembled_submodel(Expr(:block, body...)),
        level)
    stmts = _sb_hyper_configured(term_overrides, t, rho_plan, sigma_plan)
    isempty(stmts) && return base
    Base.merge(base, stmts...)
end

# `mod` is the SBBRMI caller's module: the smooth generics are BRM-owned, so
# their `base.mod` cannot see consumer-defined custom families.
function _sb_term_sd_submodel(term_overrides, t; mod::Module=@__MODULE__,
                              data=nothing, stem=nothing)
    slots = _sb_term_sd_slots(getf(t))
    all(slot -> isnothing(_sb_term_cfg(term_overrides, t, slot)), slots) &&
        return (; model=getf(t) === s ? _sb_s_generic : _sb_t2_generic,
                kwargs=NamedTuple())
    cfgs = [_sb_term_cfg(term_overrides, t, slot) for slot in slots]
    # A smooth inside a random-effect block is emitted without the model's
    # module; its configuration carries that module (`_sb_term_slot_config`).
    for cfg in cfgs
        isnothing(cfg) || (mod = get(cfg, :mod, mod))
    end
    foreach(cfg -> _sb_refuse_derived(cfg, "a smoothing scale"), cfgs)
    base = getf(t) === s ? _sb_s_generic : _sb_t2_generic
    known = findall(cfg -> !isnothing(cfg) && _sb_known_cfg(cfg), cfgs)
    isempty(known) || return _sb_known_term_sd_submodel(base, cfgs, known;
        mod, data, stem)
    priors = Any[isnothing(cfg) ? nothing : cfg.prior for cfg in cfgs]
    configured = _sb_vector_positive_priors(base, :sd_pen, priors; mod)
    (; model=configured.model, kwargs=(; configured.inputs...))
end

# A custom family is a name in the model's module `mod`, but a BRM-owned
# submodel (`_sb_mo`, `_sb_gp`, ...) keeps this module after a prior is merged
# into it, and StanBlocks looks a name up there and then in `Main`. So the
# statement carries the family itself: its density and its draws both come from
# the module that defines it, also when `Main` or another model's module has a
# family of the same name. A StanBlocks builtin and a family of this module keep
# their names.
#
# A builtin is a name the `builtin` module itself owns, as StanBlocks resolves
# it. `_brm_stan_token` is wider: it also knows StanBlocks' Julia functions, and
# a caller may give a family the name of one (`stan_code`, `stanc_check`). This
# module imports such names too, so for a model built without `mod` only the
# families it defines count, and then `Main`'s.
_sb_is_slic_builtin(name::Symbol) = (builtin = StanBlocks.stan.builtin;
    isdefined(builtin, name) && Base.which(builtin, name) === builtin)
function _sb_caller_prior_call(call, mod::Module, what)
    i = _sb_prior_family_index(call)
    family = isnothing(i) ? nothing : call.args[i]
    family isa Symbol && !_sb_is_slic_builtin(family) || return call
    caller = mod === (@__MODULE__) ? Main : mod
    family in _sb_own_names() && !(caller === mod && isdefined(mod, family)) && return call
    Expr(:call, call.args[1:i-1]..., _sb_module_family(family, caller, what),
        call.args[i+1:end]...)
end

# Where a prior's call holds its family: at the head, or as the first argument
# of the call that bounds it (`_sb_restricted_prior!`, a `truncated` prior).
function _sb_prior_family_index(call)
    Meta.isexpr(call, :call) || return nothing
    first(call.args) === StanBlocks.restricted ? _sb_family_argument(call) :
        something(_sb_truncated_family_index(call), 1)
end
function _sb_truncated_family_index(call)
    Meta.isexpr(call, :call) && first(call.args) in (StanBlocks.lower_conditioning,
        StanBlocks.upper_conditioning, StanBlocks.conditioning) || return nothing
    _sb_family_argument(call)
end
_sb_family_argument(call) = findnext(arg -> !Meta.isexpr(arg, :parameters), call.args, 2)

function _sb_mo_prior_plan(term_overrides, t, levels, data, name, raw_ref)
    k = length(levels) - 1
    cfg = _sb_term_cfg(term_overrides, t, :simplex)
    default_alpha = _sb_mo_alpha!(data, name, ones(k), raw_ref, levels)
    isnothing(cfg) && return (; model=:_sb_mo, alpha=default_alpha)

    prior = _brm_normalize_simplex_prior(cfg.spec.expression, k)
    constructor = getf(prior)
    T = _as_distribution_type(constructor)
    if !isnothing(T) && T <: Dirichlet
        isempty(getkwargs(prior)) || error("sbimpl: normalized Dirichlet simplex prior has keywords")
        original_args = getargs(cfg.spec.expression)
        alpha = if length(original_args) == 1 && only(original_args) isa Real
            _sb_mo_alpha!(data, name, fill(Float64(only(original_args)), k), raw_ref, levels)
        else
            concentration = only(getargs(prior))
            concentration isa AbstractVector{<:Real} ?
                _sb_mo_alpha!(data, name, concentration, raw_ref, levels) :
                _sb_mo_concentration_expr(concentration)
        end
        return (; model=:_sb_mo, alpha)
    end

    args = map(_sb_effect_prior_arg, getargs(prior))
    kwargs = map(_sb_effect_prior_arg, getkwargs(prior))
    rhs = _sb_caller_prior_call(
        _sb_stan_distribution_call(constructor, args, kwargs), cfg.mod, "simplex-prior")
    refs = _sb_prior_references(prior)
    rhs = _sb_bind_prior_references(rhs, refs)
    (; model=Base.merge(_sb_mo, Expr(:call, :~, :simplex_incr, rhs)),
       alpha=default_alpha)
end

function _sb_me_submodel(term_overrides, t)
    cfg = _sb_term_cfg(term_overrides, t, :latent)
    isnothing(cfg) && return (; model=:_sb_me,
                              kwargs=(; x_true_loc=0.0, x_true_scale=1.0))
    if _sb_is_normal_effect_prior(cfg.prior)
        loc, scale = _sb_effect_normal_args(cfg.prior)
        return (; model=:_sb_me, kwargs=(; x_true_loc=loc, x_true_scale=scale))
    end
    stmts = Any[]
    _sb_emit_prior!(stmts, :x_true, getf(cfg.prior), cfg.prior) || error(
        "sbimpl: latent covariate prior `$(getf(cfg.prior))` has no Stan translation")
    stmt = only(stmts)
    rhs = stmt.args[3]
    parameters = length(rhs.args) >= 2 && rhs.args[2] isa Expr &&
                 rhs.args[2].head === :parameters ? rhs.args[2] : nothing
    if isnothing(parameters)
        insert!(rhs.args, 2,
                Expr(:parameters, Expr(:kw, :n, :(num_elements(x_obs)))))
    else
        push!(parameters.args, Expr(:kw, :n, :(num_elements(x_obs))))
    end
    refs = _sb_prior_references(cfg.prior)
    stmt.args[3] = _sb_bind_prior_references(
        _sb_caller_prior_call(rhs, cfg.mod, "term-prior"), refs)
    _sb_restricted_prior!(stmt)
    (; model=Base.merge(_sb_me, stmt),
       kwargs=(; (ref => ref for ref in refs)...))
end

# The base SLIC behind each submodel name, and the exact LHS each declares `rho`
# with -- three of the six type it per-axis, three leave it a plain scalar. Val
# dispatch with NO fallback method makes a renamed or newly added submodel a
# MethodError at emission time rather than a silently unconfigured prior.
_sb_gp_submodel(::Val{:_sb_gp}) = _sb_gp

_sb_gp_submodel(::Val{:_sb_gp_aniso}) = _sb_gp_aniso

_sb_gp_submodel(::Val{:_sb_hsgp}) = _sb_hsgp

_sb_gp_submodel(::Val{:_sb_hsgp_aniso}) = _sb_hsgp_aniso

_sb_gp_submodel(::Val{:_sb_hsgp_partial}) = _sb_hsgp_partial

_sb_gp_submodel(::Val{:_sb_hsgp_partial_aniso}) = _sb_hsgp_partial_aniso

_sb_gp_submodel(::Val{:_sb_hsgp_by}) = _sb_hsgp_by

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso}) = _sb_hsgp_by_aniso

_sb_gp_submodel(::Val{:_sb_hsgp_by_levelcor}) = _sb_hsgp_by_levelcor

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_levelcor}) = _sb_hsgp_by_aniso_levelcor

_sb_gp_submodel(::Val{:_sb_hsgp_by_multigroup}) = _sb_hsgp_by_multigroup

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_multigroup}) = _sb_hsgp_by_aniso_multigroup

_sb_gp_submodel(::Val{:_sb_hsgp_by_multigroup_coordinates}) = _sb_hsgp_by_multigroup_coordinates

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_multigroup_coordinates}) =
    _sb_hsgp_by_aniso_multigroup_coordinates

_sb_gp_submodel(::Val{:_sb_hsgp_by_multigroup_inducing}) = _sb_hsgp_by_multigroup_inducing

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_multigroup_inducing}) =
    _sb_hsgp_by_aniso_multigroup_inducing

_sb_gp_submodel(::Val{:_sb_hsgp_by_multigroup_coordinates_lambda}) =
    _sb_hsgp_by_multigroup_coordinates_lambda

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_multigroup_coordinates_lambda}) =
    _sb_hsgp_by_aniso_multigroup_coordinates_lambda

_sb_gp_submodel(::Val{:_sb_hsgp_by_multigroup_inducing_lambda}) =
    _sb_hsgp_by_multigroup_inducing_lambda

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_multigroup_inducing_lambda}) =
    _sb_hsgp_by_aniso_multigroup_inducing_lambda

_sb_gp_submodel(::Val{:_sb_hsgp_latent}) = _sb_hsgp_latent

_sb_gp_submodel(::Val{:_sb_hsgp_latent_orthogonal}) = _sb_hsgp_latent_orthogonal

_sb_gp_submodel(::Val{:_sb_hsgp_latent_centered}) = _sb_hsgp_latent_centered

_sb_gp_submodel(::Val{:_sb_hsgp_matern}) = _sb_hsgp_matern

_sb_gp_submodel(::Val{:_sb_hsgp_aniso_matern}) = _sb_hsgp_aniso_matern

_sb_gp_submodel(::Val{:_sb_hsgp_latent_matern}) = _sb_hsgp_latent_matern

_sb_gp_submodel(::Val{:_sb_hsgp_latent_orthogonal_matern}) = _sb_hsgp_latent_orthogonal_matern

_sb_gp_submodel(::Val{:_sb_hsgp_latent_centered_matern}) = _sb_hsgp_latent_centered_matern

_sb_gp_submodel(::Val{:_sb_hsgp_by_matern}) = _sb_hsgp_by_matern

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_matern}) = _sb_hsgp_by_aniso_matern

_sb_gp_submodel(::Val{:_sb_hsgp_by_levelcor_matern}) = _sb_hsgp_by_levelcor_matern

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_levelcor_matern}) = _sb_hsgp_by_aniso_levelcor_matern

_sb_gp_submodel(::Val{:_sb_hsgp_kernel}) = _sb_hsgp_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_aniso_kernel}) = _sb_hsgp_aniso_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_latent_kernel}) = _sb_hsgp_latent_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_latent_orthogonal_kernel}) = _sb_hsgp_latent_orthogonal_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_latent_centered_kernel}) = _sb_hsgp_latent_centered_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_by_kernel}) = _sb_hsgp_by_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_kernel}) = _sb_hsgp_by_aniso_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_by_levelcor_kernel}) = _sb_hsgp_by_levelcor_kernel

_sb_gp_submodel(::Val{:_sb_hsgp_by_aniso_levelcor_kernel}) = _sb_hsgp_by_aniso_levelcor_kernel

_sb_gp_submodel(::Val{:_sb_gp_periodic}) = _sb_gp_periodic

_sb_gp_submodel(::Val{:_sb_hsgp_periodic}) = _sb_hsgp_periodic

function _sb_dar_submodel_expr(term_overrides, t)
    beta_cfg = _sb_term_cfg(term_overrides, t, :ar)
    sigma_cfg = _sb_term_cfg(term_overrides, t, :sigma)
    (isnothing(beta_cfg) && isnothing(sigma_cfg)) && return :_sb_dar1
    _sb_configured_term_submodel(_sb_dar1, (:beta, beta_cfg), (:sigma, sigma_cfg))
end

# The law follows `rw`'s keywords: the zero-start walk of order 1 or 2, or the
# intrinsic sum-to-zero walk (order 2 uses its level, physical slope and innovations).
function _sb_rw_submodel_expr(term_overrides, t)
    (; order, sum_to_zero) = _brm_rw_options(getkwargs(t))
    name, submodel = sum_to_zero && order == 2 ? (:_sb_rw2_sum, _sb_rw2_sum) :
        sum_to_zero ? (:_sb_rw_sum, _sb_rw_sum) :
        order == 1 ? (:_sb_rw1, _sb_rw1) : (:_sb_rw2, _sb_rw2)
    sigma_cfg = _sb_term_cfg(term_overrides, t, :sigma)
    isnothing(sigma_cfg) && return name
    _sb_configured_term_submodel(submodel, (:sigma, sigma_cfg))
end

function _sb_car_submodel_expr(term_overrides, t, type::Symbol, scaled::Bool=type === :bym2)
    rho_cfg = _sb_term_cfg(term_overrides, t, :mixing)
    sigma_cfg = _sb_term_cfg(term_overrides, t, :sigma)
    # merging a `rho` statement into the ICAR submodel would sample an unused
    # parameter: the address names nothing in this model
    type === :icar && !isnothing(rho_cfg) && error(
        "sbimpl: `$(rho_cfg.spelling)` addresses a BYM2 mixing " *
        "share, but `car(...; type=:icar)` has none")
    base = type === :bym2 ? :_sb_car_bym2 : scaled ? :_sb_car_icar_scaled : :_sb_car_icar
    (isnothing(rho_cfg) && isnothing(sigma_cfg)) && return base
    _sb_configured_term_submodel(
        type === :bym2 ? _sb_car_bym2 : scaled ? _sb_car_icar_scaled : _sb_car_icar,
        (:rho, rho_cfg), (:sigma, sigma_cfg))
end

function _sb_cdar_submodel_expr(term_overrides, t; independent::Bool=false)
    rho_cfg = _sb_term_cfg(term_overrides, t, :ar)
    sigma_cfg = _sb_term_cfg(term_overrides, t, :sigma)
    (isnothing(rho_cfg) && isnothing(sigma_cfg)) && return independent ? :_sb_cdar_iid : :_sb_cdar
    _sb_configured_term_submodel(independent ? _sb_cdar_iid : _sb_cdar,
        (:rho, rho_cfg), (:sigma, sigma_cfg))
end

# Categorical population-level predictor. Allocates K-1 betas via `_sb_cat`
# and pushes the per-row contribution column into `summands`. No data-shape
# branch: at K == 1 the usual `_sb_cat` path degenerates uniformly — `std_normal(;
# n=0)` -> `vector[0]`, `append_row(0., beta)[x]` -> an all-zero column (the lone
# level is absorbed by the intercept, or vanishes for an intercept-less
# predictor). The `PreprocEntry(:factor)` provenance is recorded for every K, so
# frozen reprocess / unseen-level fail-closed behaves identically at K == 1; and
# an `effect(...)` prior on a K == 1 block simply has zero contrasts to apply to.
#
# `r2d2` is the joint block-wide decomposition's claim on this block (see
# `_sb_ranef_r2d2_overrides`): the K-1 contrasts then take the R2D2M2 scale
# `ref * sqrt(phi[j] * R2 / ((1 - R2) * Var(dummy_j)))` through the SAME
# `_sb_cat_normal` sibling the explicit-Normal path selects, so the sampled
# `cat_<lp>_<c>_beta` carrier and every descriptor/coordinate reader are
# unchanged. The prepass has already refused an explicit `effect(lp, c)`
# override on a decomposed block, so `prior` and `r2d2` never both arrive.
#
# `cellmeans=true` (decision `0woa6hh`) is the intercept-free predictor's first
# categorical term: K cell means through the `_sb_cat_cells*` siblings, no
# reference level. `prior` is then a per-LEVEL vector (`nothing` = the default
# `Normal(0, 1)`), since each cell mean is addressable on its own. Data keys,
# the `PreprocEntry(:factor)` record and the `cat_<lp>_<c>_beta` carrier are the
# same for both codings, so replay and every coordinate reader see one shape.
function _sb_emit_cat!(stmts, data, target::Symbol, t::NamedColumn, summands;
                       prior=nothing, r2d2=nothing, cellmeans::Bool=false,
                       mod::Module=@__MODULE__)
    backing = parent(t)
    col_name = _sb_cat_block_name(target, name(t))
    idx_name = Symbol(name(t), :_idx)
    n_name   = Symbol(name(t), :_n_levels)
    # The FITTED level set drives the coefficient count. On a frozen replay it
    # comes from the recorded `PreprocEntry(:factor)`, so a prediction frame
    # carrying only a SUBSET of the training levels keeps the fitted count --
    # and with it the per-level prior vector of a cell-mean block, whose
    # `<c>_lvl_<k>` addresses are positions in that fitted order -- instead of
    # re-deriving both from the new rows.
    raw_ref = _sb_factor_replay_ref(parent(backing), name(t))
    levels = _sb_cat_levels_for_emission(data, idx_name, raw_ref, parent(backing))
    n_levels, idx = length(levels), _brm_apply_levels(levels, parent(backing))
    data[idx_name] = idx
    data[n_name]   = n_levels
    # Frozen level set drives the K-1 treatment-contrast betas; reprocess
    # re-codes a new df against it and updates the `<x>_n_levels` count key
    # (derived from raw_ref). Dimension-coupled (unseen level / changed count).
    _sb_record_preproc!(data, idx_name,
        PreprocEntry(:factor, levels, raw_ref, true))
    if cellmeans
        _sb_emit_cat_cells!(stmts, col_name, idx_name, n_name, n_levels, prior,
                            r2d2; mod)
    elseif !isnothing(r2d2)
        isnothing(prior) || error(
            "sbimpl: internal r2d2 error: categorical block `$col_name` carries " *
            "both a joint decomposition claim and an explicit contrast prior")
        r2d2.n_contrasts == n_levels - 1 || error(
            "sbimpl: internal r2d2 alignment error for `$col_name`: " *
            "$(r2d2.n_contrasts) decomposed contrasts for $(n_levels - 1) " *
            "emitted contrasts")
        share_name = Symbol(col_name, :_r2d2_share_idx)
        fall_name  = Symbol(col_name, :_r2d2_fallback)
        varx_name  = Symbol(col_name, :_r2d2_varx)
        scale_name = Symbol(col_name, :_r2d2_beta_scale)
        data[share_name] = collect(r2d2.phi_start .+ (1:(n_levels - 1)))
        data[fall_name]  = ones(Float64, n_levels - 1)
        _sb_record_static!(data, share_name)
        _sb_record_static!(data, fall_name)
        push!(stmts, :($varx_name = brm_cat_variances(
            $idx_name, $n_name, num_elements($idx_name))))
        push!(stmts, :($scale_name = brm_r2d2_scale(
            $share_name, $fall_name, $varx_name, $(r2d2.phi_name),
            $(r2d2.r2_name), $(r2d2.tau_expr), $n_name - 1, $(r2d2.n_phi))))
        push!(stmts, :($col_name ~ _sb_cat_normal(;
            x=$idx_name, n_levels=$n_name, beta_loc=0.0, beta_scale=$scale_name)))
    elseif isnothing(prior)
        push!(stmts, :($col_name ~ _sb_cat(; x=$idx_name, n_levels=$n_name)))
    elseif prior isa AbstractVector
        # One prior per contrast, from an elementwise `effect(lp, c) .~ ...`.
        length(prior) == n_levels - 1 || error(
            "sbimpl: internal effect-prior alignment error for `$col_name`: " *
            "$(length(prior)) per-contrast priors for $(n_levels - 1) contrasts")
        _sb_emit_cat_block_priors!(stmts, col_name, idx_name, n_name, prior,
            (:_sb_cat, :_sb_cat_normal, _sb_cat_generic); mod)
    elseif _sb_is_normal_effect_prior(prior)
        loc, scale = _sb_effect_normal_args(prior)
        push!(stmts, :($col_name ~ _sb_cat_normal(;
            x=$idx_name, n_levels=$n_name, beta_loc=$loc, beta_scale=$scale)))
    else
        push!(stmts, Expr(:call, :~, col_name, _sb_configured_prior_call(
            _sb_cat_prior_model(prior, n_levels - 1; mod),
            :x => idx_name, :n_levels => n_name)))
    end
    push!(summands, col_name)
end

function _sb_emit_cat_cells!(stmts, col_name::Symbol, idx_name::Symbol,
                             n_name::Symbol, n_levels::Int, prior, r2d2;
                             mod::Module=@__MODULE__)
    # The R2D2 decomposition allocates its variance shares over TREATMENT
    # contrasts (`brm_cat_variances` reads dummies `2:K`); it has no share for a
    # cell mean, so say so rather than decompose the wrong columns.
    isnothing(r2d2) || error(
        "sbimpl: categorical block `$col_name` is cell-mean coded (its predictor " *
        "has no intercept), and an `r2d2(...)` decomposition covers treatment " *
        "contrasts only. Give the predictor an intercept, keep this factor " *
        "treatment-coded with `factor(...; cmc=false)`, or leave `:contrasts` out " *
        "of the decomposition.")
    priors = isnothing(prior) ? Any[nothing for _ in 1:n_levels] : prior
    length(priors) == n_levels || error(
        "sbimpl: internal effect-prior alignment error for `$col_name`: " *
        "$(length(priors)) per-level priors for $n_levels cell means")
    _sb_emit_cat_block_priors!(stmts, col_name, idx_name, n_name, priors,
        (:_sb_cat_cells, :_sb_cat_cells_normal, _sb_cat_cells_generic); mod)
end

# Construct a private `popefs` value from the column pattern. A predictor's only
# Horseshoe column reuses the bare `_sb_horseshoe[_scaled]` submodel verbatim
# (same unscaled / scaled rule as `_sb_emit_prior!`). Several share one global
# scale, `hs_tau`, as on RKBRMI (`_rk_ast_horseshoe_block!`). `beta_pop`
# assembles the columns in order. No `n_covariates`: the vector length is fixed
# by construction, not by data.
function _sb_horseshoe_popefs_model(specs, overrides; mod::Module=@__MODULE__)
    temps = Symbol[]
    body = Any[]
    globals = [_sb_hs_scale_name(last(spec)) for spec in specs.hs if !isnothing(spec)]
    shared = length(globals) > 1
    # Different global scales are each column's ratio to a unit one.
    common = allequal(globals) ? first(globals) : 1.0
    shared && push!(body, :($_SB_HORSESHOE_TAU ~ cauchy(0.0, $common; lower=0.0)))
    for (i, (hspec, expr)) in enumerate(zip(specs.hs, overrides))
        infix = _sb_hs_temp_infix(specs.labels[i])
        if !isnothing(hspec)
            temp = Symbol(:hs_, i, :_, infix)
            local_scale, global_scale = map(_sb_hs_scale_name, hspec)
            stmt = if shared
                tau = global_scale == common ? _SB_HORSESHOE_TAU :
                    :($global_scale * $_SB_HORSESHOE_TAU)
                :($temp ~ _sb_horseshoe_column(; local_scale=$local_scale, tau=$tau))
            elseif local_scale == 1.0 && global_scale == 1.0
                :($temp ~ _sb_horseshoe())
            else
                :($temp ~ _sb_horseshoe_scaled(;
                    local_scale=$local_scale, global_scale=$global_scale))
            end
            push!(body, stmt)
            push!(temps, temp)
        elseif isnothing(expr)
            temp = Symbol(:b_, i, :_, infix)
            push!(body, :($temp ~ normal(0.0, 1.0)))
            push!(temps, temp)
        else
            temp = Symbol(:b_, i, :_, infix)
            emitted = Any[]
            _sb_emit_prior!(emitted, temp, getf(expr), expr) ||
                error("sbimpl: internal: sibling prior `$(getf(expr))` " *
                      "has no Stan translation")
            length(emitted) == 1 || error(
                "sbimpl: internal: sibling prior `$(getf(expr))` " *
                "emitted $(length(emitted)) statements, expected one")
            stmt = only(emitted)
            stmt.args[3] = _sb_caller_prior_call(stmt.args[3], mod, "effect-prior")
            push!(body, _sb_restricted_prior!(stmt))
            push!(temps, temp)
        end
    end
    push!(body, Expr(:(=), :beta_pop, Expr(:vect, temps...)))
    push!(body, Expr(:return, :(X * beta_pop)))
    # No runtime definition is needed for an anonymous submodel. Returning a
    # fresh value also keeps label-dependent names and mutable ASTs private.
    _sb_assembled_submodel(Expr(:block, body...))
end

# The single-margin forms of the families emitted by name, derived once.
const _SB_SINGLE_MARGIN_FAMILIES = Dict{Symbol,StanBlocks.SlicModel}(
    family => _sb_single_margin_ranef(getfield(@__MODULE__, family))
    for family in (:ranef_correlated, :ranef_correlated_centered,
                   :ranef_correlated_draws, :ranef_correlated_draws_centered,
                   :ranef_correlated_draws_r2d2, :ranef_correlated_draws_student_t,
                   :ranef_correlated_draws_centered_student_t,
                   :ranef_correlated_by, :ranef_correlated_by_draws))

_sb_single_margin_family(family::Symbol) = get(_SB_SINGLE_MARGIN_FAMILIES, family) do
    error("sbimpl: random-effect family `$family` has no single-margin form; " *
          "add it to `_SB_SINGLE_MARGIN_FAMILIES`")
end

# Emit a Student-t `|ID|` block: the bucket's Gaussian draws submodel -- the
# default one, or the generic one when `sd(...)` / `cor(...)` configure it,
# non-centered or, for a group in `centered_groups`, centered -- turned into its
# scale mixture by `_sb_student_t_ranef`. cv sizing works unchanged because `w`
# shares the standardized draws' size expression; `SBBRMI` refuses a group in
# both `cv_groups` and `centered_groups`.
function _sb_emit_student_t_id_bucket!(stmts, data, bucket_name, n_terms_name,
                                       gname, idx_name, n_name,
                                       dist::_BRMRanefStudentT;
                                       cv_groups, centered_groups, id_sym,
                                       ranef_effect, mod::Module, cv_size=nothing)
    centered = gname in centered_groups
    n_groups = n_name
    if gname in cv_groups
        n_groups = Symbol(bucket_name, :_n_g)
        push!(stmts, :($n_groups = $(something(cv_size, :(maximum($idx_name))))))
    end
    nu = _sb_effect_prior_arg(dist.nu)
    nu isa Real || nu isa Symbol || error(
        "sbimpl: Student-t degrees of freedom for `|$id_sym|` must be a numeric " *
        "formula constant or the name of a declared scalar parameter, got " *
        "`$(repr(nu))`")
    kwargs = Any[Expr(:kw, :group_idx, idx_name), Expr(:kw, :n_groups, n_groups),
                 Expr(:kw, :n_terms, n_terms_name)]
    if ranef_effect.has_sd || ranef_effect.has_cor
        family, base = centered ?
            (:ranef_correlated_draws_centered_generic_student_t,
             ranef_correlated_draws_centered_generic_student_t) :
            (:ranef_correlated_draws_generic_student_t,
             ranef_correlated_draws_generic_student_t)
        config = _sb_generic_ranef_submodel(ranef_effect.sd_prior, base; mod)
        model = config.model
        _sb_record_binding!(data, bucket_name, :random_effect, gname; family)
        push!(kwargs, Expr(:kw, :lkj_eta, _sb_lkj_eta_input!(data, bucket_name,
            ranef_effect.lkj_eta, data[n_terms_name])))
        append!(kwargs, [Expr(:kw, k, v) for (k, v) in config.inputs])
    else
        model = centered ? :ranef_correlated_draws_centered_student_t :
                           :ranef_correlated_draws_student_t
        _sb_record_single_margin!(data, bucket_name, gname, model, data[n_terms_name])
    end
    push!(kwargs, Expr(:kw, :nu, nu))
    push!(stmts, _sb_ranef_statement(bucket_name, model, kwargs, data[n_terms_name]))
    nothing
end

# Emit a shared `|ID|` block that holds some marginal scales and/or its
# correlation at known values (`sd(...) = value`, `cor(:, ID) = R`). Known
# scales and the known Cholesky factor are data; the remaining scales keep
# their resolved priors on one caller-level vector. Its `tau` is
#
#   every scale known  -> `<bucket>_tau`, a data vector;
#   no scale known     -> `<bucket>_tau ~ <priors>` (a known correlation only);
#   some scales known  -> `<bucket>_tau_free ~ <priors>` scattered with the data
#                         `<bucket>_tau_known` into `<bucket>_tau`.
#
# cv sizing rides the `n_groups` size expression exactly as in the sampled
# families; a Student-t block uses the derived `_student_t` family, and a group
# in `centered_groups` the `_centered_` family over the same `tau` and `L`.
function _sb_emit_known_id_bucket!(stmts, data, bucket_name, n_terms_name,
                                   gname, idx_name, n_name; cv_groups,
                                   centered_groups, id_sym, ranef_effect,
                                   mod::Module, cv_size=nothing)
    dist = ranef_effect.dist
    isnothing(dist) || _sb_refuse_centered_student_t(gname, centered_groups, id_sym)
    n_groups = n_name
    if gname in cv_groups
        n_groups = Symbol(bucket_name, :_n_g)
        push!(stmts, :($n_groups = $(something(cv_size, :(maximum($idx_name))))))
    end
    priors = ranef_effect.sd_prior
    tau = _sb_emit_known_ranef_tau!(stmts, data, bucket_name, n_terms_name,
                                    priors; mod)
    known_cor = ranef_effect.known_cor
    # `SBBRMI` refuses a group in both `cv_groups` and `centered_groups`.
    family, model = gname in centered_groups ?
        _SB_KNOWN_CENTERED_RANEF_FAMILIES[!isnothing(known_cor)] :
        _SB_KNOWN_RANEF_FAMILIES[(!isnothing(known_cor), !isnothing(dist))]
    kwargs = Any[Expr(:kw, :group_idx, idx_name), Expr(:kw, :n_groups, n_groups),
                 Expr(:kw, :n_terms, n_terms_name), Expr(:kw, :tau, tau)]
    if isnothing(known_cor)
        push!(kwargs, Expr(:kw, :lkj_eta, _sb_lkj_eta_input!(data, bucket_name,
            ranef_effect.lkj_eta, data[n_terms_name])))
    else
        L_name = Symbol(bucket_name, :_L_known)
        data[L_name] = Matrix{Float64}(cholesky(Symmetric(known_cor)).L)
        _sb_record_static!(data, L_name)
        push!(kwargs, Expr(:kw, :L, L_name))
    end
    if !isnothing(dist)
        nu = _sb_effect_prior_arg(dist.nu)
        nu isa Real || nu isa Symbol || error(
            "sbimpl: Student-t degrees of freedom for `|$id_sym|` must be a numeric " *
            "formula constant or the name of a declared scalar parameter, got " *
            "`$(repr(nu))`")
        push!(kwargs, Expr(:kw, :nu, nu))
    end
    _sb_record_binding!(data, bucket_name, :random_effect, gname; family,
        known_scales=Tuple(_brm_is_known_scale(p) ? p.value : nothing for p in priors),
        known_cor)
    push!(stmts, _sb_ranef_statement(bucket_name, model, kwargs, data[n_terms_name]))
    nothing
end

function _sb_mixture_family(components::Tuple, discrete::Bool; checked::Bool=false)
    K = length(components)
    selectors = Tuple(component.family for component in components)
    shape = Tuple((nameof(component.family), Symbol(parentmodule(component.family)),
                   component.n_args, component.int_positions) for component in components)
    key = repr((:mixture_rows, shape, discrete, checked))
    # Callable identity must survive even if two defining module objects have
    # the same printed name. The spelling only determines the emitted label.
    cache_key = (key, selectors)
    lock(_SB_GEN_LOCK) do
        get!(_SB_MIXTURE_CACHE, cache_key) do
        stem = Symbol(:brm_mixture_, _sb_stable_fingerprint(key))
        suffix = discrete ? :lpmf : :lpdf
        density = Symbol(stem, :_, suffix)
        pointwise = Symbol(density, :s)
        rng = Symbol(stem, :_rng)
        y_scalar = discrete ? :int : :real
        y_vector = discrete ? :int : :vector
        argname(k, j) = Symbol(:c, k, :_, j)
        weightname(k) = Symbol(:w, k)
        arg_indices(k) = 1:components[k].n_args
        scalar_kind(k, j) = j in components[k].int_positions ? :int : :real
        vector_kind(k, j) = j in components[k].int_positions ? :int : :vector
        scalar_formals = Any[Expr(:(::), :y, y_scalar)]
        vector_formals = Any[Expr(:(::), :y, Expr(:ref, y_vector, :n))]
        for k in 1:K
            push!(scalar_formals, Expr(:(::), weightname(k), :real))
            push!(vector_formals, Expr(:(::), weightname(k), Expr(:ref, :vector, :n)))
        end
        for k in 1:K, j in arg_indices(k)
            push!(scalar_formals, Expr(:(::), argname(k, j), scalar_kind(k, j)))
            push!(vector_formals, Expr(:(::), argname(k, j),
                                      Expr(:ref, vector_kind(k, j), :n)))
        end
        guard(label) = checked ? Any[Expr(:if,
            foldl((a, b) -> Expr(:||, a, b), Any[
                (Expr(:call, :<, weightname(k), 0) for k in 1:K)...,
                Expr(:call, :>, Expr(:call, :abs, Expr(:call, :-,
                    foldl((a, b) -> Expr(:call, :+, a, b), weightname.(1:K)), 1)),
                    1e-8)]),
            Expr(:block, Expr(:call, :reject,
                "$(label): the mixture weights of a row must be nonnegative " *
                "and sum to 1")))] : Any[]
        # One row's per-component terms `log(w_k) + term(k)`. Their
        # `log_sum_exp` is the row's density (or CDF), their `softmax` its
        # component membership; `term` is a component's density, CDF or CCDF
        # at a value, so every companion sums the same terms.
        component(selector) = (k, value) -> Expr(:call, selector, selectors[k], value,
                                          (argname(k, j) for j in arg_indices(k))...)
        # The ordinary family selectors resolve each component in its own
        # defining module and retain StanBlocks' stable CDF selection.
        density_term = component(:density)
        lcdf_term = component(:logcdf)
        lccdf_term = component(:logccdf)
        # `interval_censored` evidence: the row lies in (y, hi].
        interval_term(k, value) = Expr(:call, :log_diff_exp, lcdf_term(k, :hi),
                                       lcdf_term(k, value))
        assign_terms(term, value) = Any[Expr(:(=), Expr(:ref, :terms, k),
            Expr(:call, :+, Expr(:call, :log, weightname(k)), term(k, value)))
            for k in 1:K]
        terms(term, value) = Any[:(terms::vector[$K]), assign_terms(term, value)...]
        row_actuals = Any[Expr(:ref, weightname(k), :i) for k in 1:K]
        append!(row_actuals, (Expr(:ref, argname(k, j), :i)
                              for k in 1:K for j in arg_indices(k)))
        row_call = Expr(:call, density, Expr(:ref, :y, :i), row_actuals...)
        vector_body = quote
            rv = 0.
            for i in 1:n
                rv = rv + ($(row_call)::real)
            end
            rv
        end
        pointwise_body = quote
            rv::vector[n]
            for i in 1:n
                rv[i] = $row_call
            end
            rv
        end
        comp_rng(k) = Expr(:call, :predictive, selectors[k],
            (argname(k, j) for j in arg_indices(k))...)
        scalar_rng_body = if K == 1
            quote
                $(comp_rng(1))
            end
        else
            branch = Expr(:block, comp_rng(K))
            for k in (K - 1):-1:1
                branch = Expr(:if, Expr(:call, :(==), :k, k),
                              Expr(:block, comp_rng(k)), branch)
            end
            probabilities = Any[Expr(:(=), Expr(:ref, :probabilities, k), weightname(k))
                                for k in 1:K]
            quote
                probabilities::vector[$K]
                $(probabilities...)
                k = categorical_rng(probabilities)
                $branch
            end
        end
        vector_rng_call = Expr(:call, rng, row_actuals...)
        vector_rng_body = quote
            rv::$(Expr(:ref, y_vector, :n))
            for i in 1:n
                rv[i] = $vector_rng_call
            end
            rv
        end
        nobroadcast(x) = filter(a -> !(a isa LineNumberNode), x.args)
        scalar_sig = Expr(:(::), Expr(:call, density, scalar_formals...), :real)
        vector_sig = Expr(:(::), Expr(:call, density, vector_formals...), :real)
        splat = Expr(:..., :args)
        pointwise_sig = Expr(:(::), Expr(:call, pointwise, vector_formals...),
                             Expr(:ref, :vector, :n))
        scalar_rng_sig = Expr(:(::),
                              Expr(:call, rng, scalar_formals[2:end]...), y_scalar)
        vector_rng_sig = Expr(:(::),
                              Expr(:call, rng, Expr(:ref, y_vector, :n),
                                   vector_formals[2:end]...),
                              Expr(:ref, y_vector, :n))
        density_defs = [
            :($scalar_sig = begin
                $(guard(density)...)
                $(terms(density_term, :y)...)
                log_sum_exp(terms)
            end),
            :($vector_sig = begin
                $(nobroadcast(vector_body)...)
            end),
        ]
        pointwise_defs = [
            :($(Expr(:call, pointwise, splat)) = begin
                $(Expr(:call, density, splat))
            end),
            :($pointwise_sig = begin
                $(nobroadcast(pointwise_body)...)
            end),
        ]
        rng_defs = [
            :($scalar_rng_sig = begin
                $(nobroadcast(scalar_rng_body)...)
            end),
            :($vector_rng_sig = begin
                $(nobroadcast(vector_rng_body)...)
            end),
        ]
        # CDF companions for `censored` / `truncated` / `interval_censored`
        # over the mixture: the mixture's CDF is the weighted sum of its
        # components' CDFs. Scalar overloads only: StanBlocks broadcasts them
        # over a vector observation (stanblocks-use §8.5).
        cdf_def(label, term) = :($(Expr(:(::), Expr(:call, label, scalar_formals...),
                                        :real)) = begin
            $(guard(label)...)
            $(terms(term, :y)...)
            log_sum_exp(terms)
        end)
        lcdf_defs = [cdf_def(Symbol(stem, :_lcdf), lcdf_term)]
        lccdf_defs = [cdf_def(Symbol(stem, :_lccdf), lccdf_term)]
        # A membership function per kind of row evidence, with the bounds that
        # evidence reads as formals between `y` and the weights: per row the
        # `softmax` of the terms whose `log_sum_exp` is that row's likelihood,
        # a K-vector for one row and an `n x K` matrix for n rows.
        function membership_udf(name, bounds, body)
            label = Symbol(stem, :_membership, name)
            scalar = Any[scalar_formals[1],
                         (Expr(:(::), b, y_scalar) for b in bounds)...,
                         scalar_formals[2:end]...]
            vector = Any[vector_formals[1],
                         (Expr(:(::), b, Expr(:ref, y_vector, :n)) for b in bounds)...,
                         vector_formals[2:end]...]
            row = Expr(:call, label, Expr(:ref, :y, :i),
                       (Expr(:ref, b, :i) for b in bounds)..., row_actuals...)
            rows = quote
                rv::matrix[n, $K]
                for i in 1:n
                    probabilities::vector[$K]
                    probabilities = $row
                    for k in 1:$K
                        rv[i, k] = probabilities[k]
                    end
                end
                rv
            end
            udf = StanBlocks.ValueUDF(label, [
                :($(Expr(:(::), Expr(:call, label, scalar...),
                         Expr(:ref, :vector, K))) = begin
                    $(body...)
                    softmax(terms)
                end),
                :($(Expr(:(::), Expr(:call, label, vector...),
                         Expr(:ref, :matrix, :n, K))) = begin
                    $(nobroadcast(rows)...)
                end)], @__MODULE__)
            _SB_MIXTURE_MEMBERSHIP_FUNCTIONS[udf] = K
            udf
        end
        # A censored row at a bound is evidence that the value lies beyond it,
        # so its terms use the CDF (at `lo`) or CCDF (at `hi`); an uncensored
        # row's use the density, as the censored likelihood does.
        censored_terms(lower, upper) = begin
            branch = Expr(:block, assign_terms(density_term, :y)...)
            upper && (branch = Expr(:if, :(y >= hi),
                Expr(:block, assign_terms(_sb_mixture_upper_term(lccdf_term, discrete),
                                          :hi)...), branch))
            lower && (branch = Expr(:if, :(y <= lo),
                Expr(:block, assign_terms(lcdf_term, :lo)...), branch))
            Any[:(terms::vector[$K]), branch]
        end
        censored_bounds(lower, upper) =
            Symbol[(lower ? (:lo,) : ())..., (upper ? (:hi,) : ())...]
        family = StanBlocks.ValueFamily(stem, suffix, density_defs, pointwise_defs,
            rng_defs, @__MODULE__; lcdf=lcdf_defs, lccdf=lccdf_defs)
        _SB_MIXTURE_MEMBERSHIP[family] = (;
            membership=membership_udf(Symbol(), Symbol[], terms(density_term, :y)),
            censored=Dict((lower, upper) => membership_udf(
                    Symbol(:_censored, lower ? :_lower : Symbol(), upper ? :_upper : Symbol()),
                    censored_bounds(lower, upper), censored_terms(lower, upper))
                for (lower, upper) in ((true, false), (false, true), (true, true))),
            interval=membership_udf(:_interval, [:hi], terms(interval_term, :y)),
            components=K)
        family
        end
    end
end

_sb_mixture_membership(family::StanBlocks.ValueFamily) =
    lock(() -> get(_SB_MIXTURE_MEMBERSHIP, family, nothing), _SB_GEN_LOCK)

_sb_mixture_membership_outputs(model::StanBlocks.SlicModel) =
    _sb_mixture_membership_outputs(model.model)

function _sb_mixture_membership_outputs(body::Expr)
    found = Dict{Symbol,NamedTuple}()
    for stmt in body.args
        Meta.isexpr(stmt, :(=)) && stmt.args[1] isa Symbol &&
            Meta.isexpr(stmt.args[2], :call) || continue
        f = stmt.args[2].args[1]
        f isa StanBlocks.ValueUDF || continue
        K = lock(() -> get(_SB_MIXTURE_MEMBERSHIP_FUNCTIONS, f, nothing), _SB_GEN_LOCK)
        isnothing(K) && continue
        found[stmt.args[1]] = (; response=stmt.args[2].args[2], components=K)
    end
    found
end
