

# ==============================================================================
# SlicModel helpers (the `popefs`/`ranefs`/`popranefs`/`cdirichlet` family).
# Kept here as module-local bindings so the walker can emit calls to them by
# name.
# ==============================================================================


# The Stan data name of a class block's class count, `<response>_nonreference`
# (the response's level count minus one), bound on first use; returns it with
# the non-reference levels, in class order.
_sb_class_count_name(response::Symbol) = Symbol(response, :_nonreference)
function _sb_class_count!(data, response::Symbol)
    name = _sb_class_count_name(response)
    haskey(data, name) && error(
        "sbimpl: response `$response`: the data column `$name` collides with the " *
        "class count of its concise `CategoricalLogit(@brm(...))`; rename it")
    raw = get(data, response, nothing)
    raw isa AbstractVector || error(
        "sbimpl: `CategoricalLogit` expects an observed outcome vector for " *
        "`$response`, got $(typeof(raw))")
    fit = _brm_response_levels(response, raw; prefix="sbimpl").fit
    fit.n_levels >= 2 || error(
        "sbimpl: `CategoricalLogit($response)` has $(fit.n_levels) outcome level; a " *
        "categorical response needs at least two levels")
    data[name] = fit.n_levels - 1
    (; name, levels=fit.levels[2:end])
end

# A class block's submodel call: the default standard-normal coefficients, or
# one Normal law per design column, shared by its classes.
function _sb_class_population_call(X_name::Symbol, n_classes::Symbol, overrides,
                                   response::Symbol)
    (isnothing(overrides) || all(isnothing, overrides)) &&
        return :(_popefs_classes(; X=$X_name, n_classes=$n_classes))
    all(_sb_is_normal_effect_prior, overrides) || error(
        "sbimpl: response `$response`: on SBBRMI the coefficients of a concise " *
        "`CategoricalLogit(@brm(...))` take Normal priors; " *
        "$(join(unique(sprint(_show_call_head, getf(p)) for p in overrides
            if !isnothing(p) && !_sb_is_normal_effect_prior(p)), ", ")) is not built")
    loc, scale = Any[0.0 for _ in overrides], Any[1.0 for _ in overrides]
    for i in eachindex(overrides)
        isnothing(overrides[i]) && continue
        loc[i], scale[i] = _sb_effect_normal_args(overrides[i])
    end
    :(_popefs_classes_normal(; X=$X_name, n_classes=$n_classes,
        beta_loc=$(Expr(:vect, loc...)), beta_scale=$(Expr(:vect, scale...))))
end


# Construction side-channel: the membership outputs emitted so far, as
# `output => response` pairs, checked against the model's names after emission.
const _SB_MIXTURE_MEMBERSHIPS_KEY = :__brm_mixture_memberships__
# Synchronize every cache lookup and publication. Generated families own their
# syntax and are read-only after construction; they install no Julia bindings
# or methods. One reentrant lock also permits nested family construction.
const _SB_GEN_LOCK = ReentrantLock()
const _SB_HS_PLANS_KEY = :__brm_hs_plans__
# The class-block predictors (`_brm_class_blocks`), each mapped to its
# `CategoricalLogit` response, for the population emitter.
const _SB_CLASS_BLOCKS_KEY = :__brm_class_blocks__
# Set when a construction re-emits a fitted model on other rows
# (`generative_plan(plan, new_df)`), whose fitted draws are evaluated there.
# Checks that judge a model by its own data, such as an R2D2 budget's refusal
# of a constant column, apply only to a construction without it or frozen
# preprocessing (`_sb_builds_on_own_data`).
const _SB_REPLAY_KEY = :__brm_replay__

function _sb_stable_fingerprint(s::AbstractString)
    h = UInt64(0xcbf29ce484222325)
    for b in codeunits(s)
        h = (h ⊻ UInt64(b)) * UInt64(0x100000001b3)
    end
    string(h, base=16)
end

function _sb_vector_prior_parts(priors; positive::Bool=true, mod::Module=Main)
    isempty(priors) && error("sbimpl: a vector prior requires at least one element")
    calls, actuals, shape, argkinds = Any[], Any[], Any[], Symbol[]
    nextarg = 0
    for prior0 in priors
        prior = isnothing(prior0) ? ExprColumn(Normal) : prior0
        emitted = Any[]
        _sb_emit_prior!(emitted, :x, getf(prior), prior) || error(
            "sbimpl: vector prior `$(getf(prior))` has no Stan translation")
        rhs = only(emitted).args[3]
        # A `truncated` law passes its family as an argument, which the generated
        # family takes as a value: the caller's own family, not its name.
        getf(prior) === truncated && (rhs = _sb_caller_prior_call(rhs, mod, "vector-prior"))
        parameters = findfirst(a -> a isa Expr && a.head === :parameters, rhs.args)
        bounds = Dict{Symbol,Float64}()
        if !isnothing(parameters)
            for kw in rhs.args[parameters].args
                kw.head === :kw || continue
                value = kw.args[2]
                value isa Real || error(
                    "sbimpl: vector-prior `$(kw.args[1])` bounds must currently " *
                    "be numeric constants; moving bounds are not representable " *
                    "by the retained whole-vector declaration")
                bounds[kw.args[1]] = Float64(value)
            end
        end
        rawargs = Any[a for a in rhs.args[2:end] if !(a isa Expr && a.head === :parameters)]
        rawargs = Any[try _sb_gp_scale_const(a) catch; a end for a in rawargs]
        names = Symbol[]
        for (j, arg) in enumerate(rawargs)
            selector = arg isa Function
            actual = arg
            nextarg += 1
            push!(names, Symbol(:arg_, nextarg)); push!(actuals, actual)
            # Retained family callables are compile-time StanBlocks tokens, not
            # real-valued hyperparameters. Keep their formals untyped so any
            # composed distribution can dispatch density/predictive generically.
            push!(argkinds, selector ? :selector : :real)
        end
        dist = rhs.args[1]
        own = _sb_vector_prior_own_bounds(prior, bounds)
        lower = get(bounds, :lower, positive ? 0.0 : nothing)
        positive && (lower = max(0.0, lower))
        upper = get(bounds, :upper, nothing)
        T = _as_distribution_type(getf(prior))
        if !isnothing(T) && T <: Uniform && length(rawargs) == 2 && all(x -> x isa Real, rawargs)
            lower = isnothing(lower) ? Float64(rawargs[1]) : max(lower, Float64(rawargs[1]))
            upper = isnothing(upper) ? Float64(rawargs[2]) : min(upper, Float64(rawargs[2]))
        end
        !isnothing(lower) && !isnothing(upper) && lower >= upper &&
            error("vector prior has empty support")
        # The density keeps the law's own normalization, so the mass a tighter
        # declared bound cuts off is missing from it. That is a constant unless
        # the law reads a name (`_sb_vector_prior_call`).
        reads = Set{Symbol}()
        foreach(arg -> _sb_vector_prior_dependencies!(reads, arg), rawargs)
        cut = !isempty(reads) && (something(lower, -Inf) > own.lower ||
                                  something(upper, Inf) < own.upper)
        push!(calls, (; dist, names, lower, upper, cut))
        push!(shape, (dist, Tuple(argkinds[end-length(names)+1:end]), lower, upper))
    end
    calls, actuals, shape, argkinds
end

# The bounds a margin's law is normalized for: its family's support, and a
# `truncated` law's `bounds`. Distributions defines `minimum` and `maximum` of a
# family's type when no parameter moves them. Any other support counts as
# unbounded here.
function _sb_vector_prior_own_bounds(prior, bounds)
    truncation = getf(prior) === truncated
    law = truncation ? _as_expr_column(first(getargs(prior))) : prior
    T = isnothing(law) ? nothing : _as_distribution_type(getf(law))
    fixed(extreme) = T isa Type && parentmodule(which(extreme, Tuple{Type{T}})) === Distributions
    lower = fixed(minimum) ? Float64(minimum(T)) : -Inf
    upper = fixed(maximum) ? Float64(maximum(T)) : Inf
    truncation || return (; lower, upper)
    (; lower=max(lower, get(bounds, :lower, -Inf)), upper=min(upper, get(bounds, :upper, Inf)))
end

function _sb_vector_prior_selector(dist::Symbol, mod::Module)
    # A Symbol head names a family TOKEN. StanBlocks builtins keep precedence,
    # which its Julia functions do not have (`_sb_is_slic_builtin`);
    # a consumer-registered `@deffun` family resolves in the model module (the
    # same builtin -> mod -> Main chain `forward!` uses when the emitted model
    # is traced). Looking ONLY in StanBlocks made every custom family crash at
    # lowering time with `UndefVarError: <family> not defined`.
    token = _sb_is_slic_builtin(dist) ? _brm_stan_token(dist) : nothing
    token === nothing ? _sb_module_family(dist, mod, "vector-prior") : token
end
_sb_vector_prior_selector(dist, _mod) = dist

# The family a caller's `@deffun` defines as `dist`: the model module's, or `Main`'s.
function _sb_module_family(dist::Symbol, mod::Module, what)
    isdefined(mod, dist) && return getfield(mod, dist)
    mod !== Main && isdefined(Main, dist) && return getfield(Main, dist)
    error(
        "sbimpl: $what family `$dist` is not defined in StanBlocks, ",
        "the model module `$mod`, or Main. A custom family registered ",
        "with `_sb_stan_dist_name` must also define its StanBlocks ",
        "`$(dist)_lpdf` triad in the module passed as `mod` to `SBBRMI`.")
end

# Resolve SLIC macros in fresh generated syntax without requiring the caller's
# module to import their names. ValueFamily still traces the bodies in the
# caller's actual module, where custom density companions resolve.
_sb_anchor_slic_macrohead(s::Symbol) = _brm_stan_ref(s)
_sb_anchor_slic_macrohead(d::Expr) =
    d.head === :. ? _brm_stan_ref(d.args[2].value) : d
function _sb_anchor_slic_macrocalls!(ex::Expr)
    ex.head === :macrocall && (ex.args[1] = _sb_anchor_slic_macrohead(ex.args[1]))
    foreach(a -> a isa Expr && _sb_anchor_slic_macrocalls!(a), ex.args)
    ex
end

# One side of a generated vector prior's declaration bound. A side no
# coordinate bounds has none; a bound every coordinate shares stays the scalar
# Stan spelling; otherwise the bound is coordinate-specific, and a coordinate
# without one takes the infinite value Stan's constraining transforms treat as
# absent (the identity on that coordinate). StanBlocks keeps a numeric vector
# bound on the one native declaration (`vector<lower=[...]'>`), so the sampler
# never leaves any column's support, inits included.
function _sb_vector_prior_bound(bounds, unbounded::Float64)
    all(isnothing, bounds) && return nothing
    all(!isnothing, bounds) && allequal(bounds) && return first(bounds)
    Float64[isnothing(b) ? unbounded : b for b in bounds]
end


"""Coordinate records of a BRM-generated vector-prior family, or `nothing`."""
_sb_vector_prior_coordinates(family) = nothing

# The call `configured.model(; kwargs..., <its prior inputs>...)`.
_sb_configured_prior_call(configured, kwargs::Pair...) =
    Expr(:call, configured.model, Expr(:parameters,
        (Expr(:kw, key, value) for (key, value) in kwargs)...,
        (Expr(:kw, key, value) for (key, value) in configured.inputs)...))

function _sb_direct_vector_prior(target::Symbol, prior, nvalue; positive::Bool)
    emitted = Any[]
    _sb_emit_prior!(emitted, target, getf(prior), prior) || return nothing
    stmt = only(emitted)
    _sb_apply_prior_bounds!(stmt, prior; lower=positive ? 0.0 : nothing)
    rhs = stmt.args[3]
    parameters = findfirst(a -> a isa Expr && a.head === :parameters, rhs.args)
    n_kw = Expr(:kw, :n, nvalue)
    if isnothing(parameters)
        insert!(rhs.args, 2, Expr(:parameters, n_kw))
    else
        any(kw -> kw isa Expr && kw.head === :kw && kw.args[1] === :n,
            rhs.args[parameters].args) && error(
                "sbimpl: direct vector prior unexpectedly supplied its own `n`")
        insert!(rhs.args[parameters].args, 1, n_kw)
    end
    _, actuals, _, _ = _sb_vector_prior_parts((prior,); positive)
    dependencies = Set{Symbol}()
    foreach(arg -> _sb_vector_prior_dependencies!(dependencies, arg), actuals)
    (; statement=_sb_restricted_prior!(stmt), dependencies=sort!(collect(dependencies)))
end


_sb_is_vcat_prior(statement) = Meta.isexpr(statement.args[3], :call) &&
    statement.args[3].args[1] === :vcat

# The one `lhs ~ <vector prior>` statement for per-margin `priors` (`nothing`
# is the default `Normal()` margin), and the model names its arguments read.
# `positive` adds `lower=0` to every margin. `scope` is the module the
# statement is traced in: a direct native family must resolve there.
# `declaration` is the target's typed declaration in the merged base, if any.
# `vcat=false` keeps the margins out of StanBlocks' `vcat` prior family, which
# a plate cell cannot hold yet; they take the generated family instead.
function _sb_vector_prior_statement(lhs, target::Symbol, priors, nvalue;
                                    positive::Bool, mod::Module, scope::Module,
                                    declaration=lhs isa Symbol ?
                                        Expr(:(::), lhs, Expr(:ref, :vector, nvalue)) : lhs,
                                    vcat::Bool=true, matrix_inputs=nothing)
    priors = Any[isnothing(prior) ? ExprColumn(Normal) : prior for prior in priors]
    # Stan's native univariate families vectorise over their variate. When every
    # margin has the exact same mapped distribution, retain that natural Stan
    # spelling instead of synthesising a coordinate-by-coordinate UDF. Builtin
    # margins that differ take native per-family blocks; custom, composed or
    # flat margins keep the general generated-family path.
    # The direct statement only resolves families visible in `scope` (the
    # BRM-owned base for a merged submodel): a consumer-registered distribution
    # type (`_sb_stan_dist_name(::Type{<:MyPrior})`) whose StanBlocks family
    # lives in `mod` must take the generated-family path, which traces in `mod`.
    if !isempty(priors) && all(prior -> isequal(prior, first(priors)), priors)
        T = _as_distribution_type(getf(first(priors)))
        family = isnothing(T) ? nothing : _sb_stan_dist_name(T)
        if family isa Symbol &&
           _brm_distribution_shape(first(priors)) ==
               (Distributions.Univariate, Distributions.Continuous) &&
           (_sb_is_slic_builtin(family) || isdefined(scope, family))
            direct = _sb_direct_vector_prior(target, first(priors), nvalue; positive)
            isnothing(direct) || return direct
        end
    end
    native = _sb_native_vector_prior(target, priors, nvalue; positive, mod, declaration, matrix_inputs)
    isnothing(native) || (!vcat && _sb_is_vcat_prior(native.statement)) || return native
    family, args, cut = _sb_vector_prior_family(priors; positive, mod)
    # Intrinsic bounds belong to the value family, including when this
    # parameter is redrawn in generated quantities.
    rhs = _sb_vector_prior_call(family, args, nvalue, cut)
    dependencies = Set{Symbol}()
    foreach(arg -> _sb_vector_prior_dependencies!(dependencies, arg), args)
    (; statement=Expr(:call, :~, lhs, rhs), dependencies=sort!(collect(dependencies)))
end


# Only a vector prior's positional arguments read the caller: its keyword
# blocks hold the base's size expression and numeric bounds.
_sb_bind_vector_prior_inputs(value, refs) = _sb_bind_prior_references(value, refs)
function _sb_bind_vector_prior_inputs(value::Expr, refs)
    value.head === :parameters && return value
    value.head === :call || return _sb_bind_prior_references(value, refs)
    Expr(:call, first(value.args),
         (_sb_bind_vector_prior_inputs(arg, refs) for arg in value.args[2:end])...)
end

_sb_vector_prior_dependencies!(_out, _value) = nothing
_sb_vector_prior_dependencies!(out, value::Symbol) = push!(out, value)
function _sb_vector_prior_dependencies!(out, value::Expr)
    args = value.head === :call ? @view(value.args[2:end]) : value.args
    foreach(arg -> _sb_vector_prior_dependencies!(out, arg), args)
end


# ---- Student-t random effects: a Gaussian scale mixture --------------------
#
# A Student-t block keeps its Gaussian submodel and adds one positive weight per
# group level, `w[j] ~ inv_gamma(nu / 2, nu / 2)`, scaling every effect of level
# `j` by `sqrt(w[j])`. Integrating `w` out leaves a multivariate t with `nu`
# degrees of freedom and the block's Gaussian scale matrix
# `diag(tau) * L * L' * diag(tau)` -- brms' `gr(..., dist = "student")`
# construction (Pinheiro, Liu & Wu 2001). Because one weight is shared by all of
# a level's coefficients the law stays elliptical and `L` keeps its meaning.
#
# Given `w` the block is still Gaussian, so each Student-t submodel is DERIVED
# from its Gaussian one instead of being written a second time: the weight
# statement is inserted and the level's Gaussian deviation is scaled by
# `sqrt(w)` where the shape puts it. `n_groups` sizes `w` exactly as it sizes
# the standardized draws, so a cv-tainted size moves `w` to generated
# quantities together with them and a fresh level draws its own weight. `nu` is
# a submodel input: a numeric formula constant, or an already-declared sampled
# scalar passed by name.
#
# Shapes (`_sb_student_t_mix!`):
#   :level_rows      non-centered draws; the returned `n_groups x n_terms`
#                    matrix is rescaled row by row.
#   :centered_rows   centered (`centered_groups`); the effect `b[j]` is the
#                    parameter, so its law gets level `j`'s Cholesky factor
#                    scaled by `sqrt(w[j])` (`multi_normal_cholesky0_scaled`).
#   :centered_plate  the configured-scale centered plate; the same scaling
#                    inside the plate cell, `sqrt(w[g]) * C`.
# The centered shapes keep the effect itself as the parameter, so the centered
# Student-t block is `b[j] | w[j] ~ MVN(0, w[j] * Sigma)` exactly.
const _SB_STUDENT_T_RANEF_SHAPES = Dict{Symbol,Symbol}(
    :ranef_correlated_draws => :level_rows,
    :ranef_correlated_draws_generic => :level_rows,
    :ranef_correlated_draws_known_scale => :level_rows,
    :ranef_correlated_draws_known_cor => :level_rows,
    :ranef_correlated_draws_centered => :centered_rows,
    :ranef_correlated_draws_centered_generic => :centered_plate,
)

_sb_student_t_ranef_family(family::Symbol) = Symbol(family, :_student_t)

# Index of the body's top-level `~` statement whose right side satisfies `f`.
function _sb_student_t_law_at(body, family, f, what)
    at = findall(s -> Meta.isexpr(s, :call) && s.args[1] === :~ && f(s.args[3]),
                 body.args)
    length(at) == 1 || error(
        "sbimpl: random-effect submodel `$family` has $(length(at)) $what " *
        "statements; its Student-t form needs exactly one")
    only(at)
end

# Rewrite the Gaussian body in place; returns the statement index the weight
# statement goes before.
function _sb_student_t_mix!(::Val{:level_rows}, body, family)
    at = findfirst(s -> Meta.isexpr(s, :return), body.args)
    isnothing(at) && error("sbimpl: random-effect submodel `$family` has no `return`")
    returned = only(body.args[at].args)
    body.args[at] = Expr(:return, :(diag_pre_multiply(sqrt(w), $returned)))
    at
end

function _sb_student_t_mix!(::Val{:centered_rows}, body, family)
    at = _sb_student_t_law_at(body, family,
        rhs -> Meta.isexpr(rhs, :call) && rhs.args[1] === :multi_normal_cholesky0,
        "`multi_normal_cholesky0`")
    law = body.args[at].args[3]
    body.args[at].args[3] = :(multi_normal_cholesky0_scaled(sqrt(w), $(only(law.args[2:end]))))
    at
end

function _sb_student_t_mix!(::Val{:centered_plate}, body, family)
    at = _sb_student_t_law_at(body, family,
        rhs -> Meta.isexpr(rhs, :do) && Meta.isexpr(rhs.args[1], :call) &&
               rhs.args[1].args[1] === :plate,
        "`plate`")
    cell = body.args[at].args[3].args[2]
    g = only(cell.args[1].args)
    laws = findall(s -> Meta.isexpr(s, :call) && s.args[1] === :~ &&
                        Meta.isexpr(s.args[3], :call) &&
                        s.args[3].args[1] === :multi_normal_cholesky,
                   cell.args[2].args)
    length(laws) == 1 || error(
        "sbimpl: the plate cell of `$family` has $(length(laws)) " *
        "`multi_normal_cholesky` statements; its Student-t form needs exactly one")
    law = cell.args[2].args[only(laws)].args[3]
    location, scale = law.args[2:end]
    law.args[3] = :(sqrt(w[$g]) * $scale)
    at
end


# ---- One-margin blocks: no correlation factor -------------------------------
#
# A block with one margin has no correlation: its 1x1 Cholesky factor is the
# constant 1. So a correlated family called for one margin takes its
# single-margin form, derived here: the correlation factor's declaration and
# LKJ density are dropped, and the block scales by `diag_matrix(tau)` where
# the family scales by `diag_pre_multiply(tau, L)`. This is what `ranef_slope`
# does and what RKBRMI's group effects do at K = 1. The block keeps its
# family name: the family's readers already treat one margin as uncorrelated
# (no `L` coordinates, unit correlation).
#
# The factor is `L ~ lkj_corr_cholesky(...)`, or a stratified family's
# `L_s ~ plate(...)` of them, read through a cell alias `L_g = L_s[s]`. Any
# other read of it is an error: the transform must not guess. `strict=false`
# returns `nothing` instead, for a caller that only asks whether a form exists
# (the SBBRMI display's template list).
_sb_is_lkj_law(x) = Meta.isexpr(x, :call) && x.args[1] === :lkj_corr_cholesky
_sb_holds_lkj_law(x) = _sb_is_lkj_law(x) ||
    (x isa Expr && any(_sb_holds_lkj_law, x.args))
_sb_bound_name(x::Symbol) = x
_sb_bound_name(x::Expr) = Meta.isexpr(x, :(::)) ? _sb_bound_name(x.args[1]) : nothing
_sb_bound_name(_) = nothing

# A plate cell's `local x ~ …`, `local x = …` or `local x::T` (StanBlocks
# 0.2.20) declares a fresh cell binding that shadows an outer `x` in the whole
# cell. The name it declares, or `nothing` for any other statement.
function _sb_local_name(x)
    Meta.isexpr(x, :local, 1) || return nothing
    s = only(x.args)
    lhs = Meta.isexpr(s, :(=), 2) ? s.args[1] :
        Meta.isexpr(s, :call, 3) && s.args[1] === :~ ? s.args[2] : s
    _sb_bound_name(lhs)
end


# The submodel and keywords that emit one block with `n_terms` margins:
# `model` itself, or its single-margin form without the `lkj_eta` only the
# dropped LKJ density read. `model` is a family's name or a `SlicModel`.
_sb_ranef_model(model::Symbol, n_terms::Integer) = n_terms == 1 ?
    _sb_single_margin_family(model) : model

_sb_ranef_kwargs(kwargs, n_terms::Integer) = n_terms == 1 ?
    filter(kw -> !(Meta.isexpr(kw, :kw) && kw.args[1] === :lkj_eta), kwargs) : kwargs

# The data field holding a block's LKJ concentration, so one Stan program serves
# every value (user principle `0ikeidi`). A single margin reads none. A replay
# keeps the fitted value, as it keeps the program of a fit that spelled it.
function _sb_lkj_eta_input!(data, bucket_name, eta, n_terms::Integer)
    n_terms == 1 && return eta
    key = Symbol(bucket_name, :_lkj_eta)
    haskey(data, key) && error(
        "sbimpl: `$bucket_name` reserves data key `$key`, but that name is already used")
    data[key] = Float64(eta)
    _sb_record_static!(data, key)
    key
end


# ---- Correlation across the levels of a grouping (`gr(g; cor=...)`) --------
#
# A block whose grouping carries a level correlation (src/level_correlation.jl)
# draws its `n_groups x n_terms` effects exactly as its Gaussian non-centered
# family does, and multiplies them on the left by `L_level`, the lower Cholesky
# factor of the levels' correlation matrix: the sampled `LKJCholesky`
# declaration the formula names, or a data factor. Each coefficient's effects
# then have correlation `L_level * L_level'` across levels while one level's
# coefficients keep the block's own scales and correlation, so the block's law
# is `Omega ⊗ Sigma` (the intrinsic coregionalisation model). The families are
# derived from their base bodies, like the Student-t ones, so they cannot drift.
# The standardized draws stay `z_flat`; the returned effects are correlated.
const _SB_LEVEL_CORRELATED_RANEF_BASES = (
    :ranef_correlated_draws, :ranef_correlated_draws_generic,
    :ranef_correlated_draws_known_scale, :ranef_correlated_draws_known_cor)

_sb_level_correlated_family(family::Symbol) = Symbol(family, :_levelcor)


# ---- cv-contagious sizing (opt-in; for out-of-sample / CV models) ------------
#
# There are NO `_cv` submodels. There used to be three; all three are gone. The
# behaviour is not: it is now a property of the CALL SITE, because every
# non-centered submodel above takes `n_groups` as an ordinary kwarg.
#
# StanBlocks' cv-contagion (see StanBlocks forward.jl:321 + types.jl:215):
# a parameter taints to a `:quantities` (generated-quantities re-draw) qual iff
# its TYPE is cv, and a type is cv iff its own flag OR *any element of its size*
# is cv. So a random effect flips to a GQ population re-draw exactly when its
# SIZE traces from a cv-marked input.
#
# The emitters therefore pass, for a group `g`:
#
#   n_groups = n_<g>              (a standalone data scalar -- no taint; the RE
#                                  stays a fitted parameter: the ordinary build)
#   n_groups = maximum(<g>_idx)   (for `g in cv_groups`; `maximum` propagates the
#                                  taint from `maybecv(:<g>_idx)` into the
#                                  declared size via passes.jl:23, flipping the
#                                  draw to a generated-quantities re-draw)
#
# `L`/`tau` keep their `n_terms` (untainted) sizing either way, so under marking
# ONLY the standardised draw is re-drawn -- a leave-all-out population re-draw
# from the fitted covariance, the semantics confirmed for QT's `source` knob.
# It stays OPT-IN via `SBBRMI(...; cv_groups=...)`; a build without it emits the
# `n_<g>` form.
#
# WHY THE DUPLICATES EXISTED, AND WHY MOST DO NOT NOW. A `_cv` sibling was only
# needed where a submodel computed its size internally and could not receive a
# tainted caller size. StanBlocks `0421b28` closes the plate-outer routing gap:
# a cv-tainted outer size now moves the affected plate cells (and their derived
# result) to generated quantities. The flat correlated floors above remain
# deliberate for speed and a single ordinary/cv submodel; the former typed-LHS
# stratified floor is now the native constrained-matrix plate spelling below.
# Centered emission still cannot carry a cv taint -- see below.

# ---- centered ranef variants (opt-in; for strong per-group likelihoods) ------
#
# The default (and `_cv`) submodels above are NON-CENTERED: the sampled
# parameter is a standardised `z ~ std_normal()` and the scale is applied
# downstream (`diag_pre_multiply(tau, L) * z`). That geometry is the right
# default for weak per-group likelihoods (few observations per level), which is
# brms' default and the shape every existing BRM model was fitted under.
#
# It is the WRONG choice when the per-group likelihood is strong -- dense
# repeated measurement per level, e.g. a PK model with many samples per subject.
# There the non-centered funnel inverts and the centered parameterization, in
# which the per-group effect IS the sampled parameter with the covariance as its
# prior, samples better. These variants emit that form:
#
#   b_cols ~ plate(; outer=(n_groups,)) do g
#       bc::vector[n_terms] ~ multi_normal_cholesky(0, diag_pre_multiply(tau, L))
#       bc
#   end
#
# They are OPT-IN per grouping factor via `SBBRMI(...; centered_groups=[:g])`:
# a group not named here is emitted by the non-centered path above, untouched by
# anything in this section. The returned VALUE is identical in distribution to
# the non-centered sibling's -- only the parameterization (and hence the
# unconstrained coordinate system) differs, so fitted draws are NOT
# interchangeable between the two.
#
# Shape: the per-group effect is declared typed-LHS as `array[n_groups]
# vector[n_terms]` and sampled with ONE vectorised `multi_normal_cholesky` call,
# rather than as a plate over a per-cell `multi_normal_cholesky`. Both transpile
# and both are stanc-clean. The reason to prefer the typed-LHS spelling is the
# Cholesky LOG-DETERMINANT: Stan evaluates `log(diagonal(L))` once per
# `multi_normal_cholesky` CALL, so `n_groups` per-cell calls pay it `n_groups`
# times where one array-vectorised call pays it once. A plate cannot express a
# vectorised MVN, so this is a floor the plate spelling cannot reach.
#
# Measured (BridgeStan us/gradient, n_terms=5, identical posterior -- gradients
# agree to 2.6e-13, log-densities differ by exactly the dropped normalisation
# constant n_groups*K/2*log(2pi)):
#
#                                     n_groups=200   n_groups=1000
#   plate, cell body written inline    198.3          859.4
#   plate, invariants hoisted          138.7          537.4
#   typed-LHS (this file)               85.0          348.7
#
# Note what the middle row says: MOST of the naive plate's disadvantage was not
# the plate concept, it was that `diag_pre_multiply(tau, L)` and `rep_vector(0.,
# n_terms)` were emitted INSIDE the per-cell loop where they are loop-invariant.
# That is FIXED UPSTREAM as of StanBlocks `94a71a0` (snag
# `benchmarked-brm-20aa0361` item 1): the emitter now hoists loop-invariants out
# of plate bodies itself, so the top row collapses onto the middle one and the
# rows above are kept only as the record of how the gap was decomposed.
# StanBlocks re-measured it at n_groups=1000 as 728.8 -> 476.9 us/grad centered,
# 626.3 -> 308.4 non-centered, both matching a hand-hoisted control exactly.
#
# The residual 1.5-1.6x is the logdet, and it is the whole justification for
# spelling this one differently from the rest of the file. It is a real cost in
# idiom uniformity, accepted deliberately, not an oversight. Closing it needs
# StanBlocks to collapse a plate whose cell body is a single `~` over a
# multivariate distribution with cell-invariant parameters into one
# array-vectorised call -- item 2 of that same snag, still open and not yet
# filed as its own row. If it lands, this submodel can go back to a plate and
# this whole comment can go with it.
#
# Scope: centered emission is NOT combinable with cv-contagious sizing. A
# centered block's sampled parameter is the per-group effect itself, so it has
# no separate non-centered draw whose plate-outer size can carry the cv taint.
# Stratified centered emission is additionally not built. `SBBRMI` rejects the
# combination explicitly rather than silently emitting an in-sample block.


# Stratified gather + Cholesky scale, kept as a Stan function (loops are not
# allowed in @slic bodies, but they are allowed in @deffun bodies). For each
# group g, pick the stratum s = stratum_idx[g] and compute
#   b[g, :] = (diag_pre_multiply(tau[s, :], L[s, :, :]) * z[g, :])'.

# ---- group-block toy demo term -----------------------------------------------
#
# sb_group_demo: demonstrates the inverted-control group-block mechanism.
# Allocates 2 correlated per-group params via ranef_correlated_draws (proper
# 2x2 LKJ block), receives them as `group_block` (n_groups x 2 matrix), and
# returns the per-obs sum of both per-group params.
# No docstring (docstring → @deffun AssertionError gotcha; see primer).
function sb_group_demo end


# sb_group_clamped_demo: proves the general structured-latent floor's
# clamped / non-normal element-wise prior path (decision 10uz10q, the obs_scale
# shape). Declares a `matrix<lower=0>[n_groups, 2]` latent with an element-wise
# Exponential prior — the per-assay `matrix<lower=0>[n_assays,2]` observation
# scale shape. Not a wired consumer; it exists so a transpile probe can confirm
# the floor emits a valid positively-constrained matrix param with a non-normal
# prior. Returns the per-obs sum of both clamped per-group params.
# No docstring (docstring → @deffun AssertionError gotcha; see primer).
function sb_group_clamped_demo end


function addprop end

# One variance law serves the typed Stan declarations and the native graph;
# only the spelling of the additive square varies. Stan's vector sqrt is
# intrinsic; native Julia spells it as a broadcast.
_brm_addprop_variance(add_square) = :($add_square .+ (loc .* prop).^2)
# The native definition serves scalar and per-location scales alike.
const _BRM_ADDPROP_VARIANCE = _brm_addprop_variance(:(add .^ 2))

# Each scale is one value for every location, or one value per location. A
# per-location `add` is squared elementwise; a shared `add` keeps `add^2`, so
# the shared-scale helper's Stan source, and every descriptor id hashed from
# it, is unchanged.
const _BRM_ADDPROP_ADD_SCALES = ((:real, :(add^2)), (:(vector[n]), :(add .^ 2)))
const _BRM_ADDPROP_PROP_SCALES = (:real, :(vector[n]))


function _rk_callable_source!(definitions, bindings, entry, ::typeof(addprop))
    definition = Expr(:(=), Expr(:call, entry, :loc, :add, :prop),
        Expr(:block, Expr(:return,
            _rk_ast_dotted(:sqrt, deepcopy(_BRM_ADDPROP_VARIANCE)))))
    push!(definitions, Expr(:macrocall,
        Expr(:., :ReactiveKernels, QuoteNode(Symbol("@kernel"))),
        LineNumberNode(0), definition))
    :done
end
# Each scale entry reads only its own location entry.
_rk_rowwise_callable(::typeof(addprop)) = true


# A categorical block whose coefficients each carry a prior (`nothing` = the
# default `Normal(0, 1)`), as `col_name ~ <block submodel>`: the plain submodel
# when none is set, its Normal sibling over per-coefficient locations and
# scales when all are Normal (one shared pair keeps Stan's scalar spelling, the
# statement a single block-wide prior emits), else the generic base with one
# statement per coefficient. `submodels` is the coding's
# `(plain, normal, generic)` triple.
function _sb_emit_cat_block_priors!(stmts, col_name::Symbol, idx_name::Symbol,
                                    n_name::Symbol, priors, submodels;
                                    mod::Module=@__MODULE__)
    plain, normal, generic = submodels
    if all(isnothing, priors)
        push!(stmts, :($col_name ~ $plain(; x=$idx_name, n_levels=$n_name)))
    elseif all(_sb_is_normal_effect_prior, priors)
        beta_loc = Any[0.0 for _ in priors]
        beta_scale = Any[1.0 for _ in priors]
        for i in eachindex(priors)
            isnothing(priors[i]) && continue
            beta_loc[i], beta_scale[i] = _sb_effect_normal_args(priors[i])
        end
        shared = !isempty(priors) && allequal(beta_loc) && allequal(beta_scale)
        loc = shared ? first(beta_loc) : Expr(:vect, beta_loc...)
        scale = shared ? first(beta_scale) : Expr(:vect, beta_scale...)
        push!(stmts, :($col_name ~ $normal(;
            x=$idx_name, n_levels=$n_name, beta_loc=$loc, beta_scale=$scale)))
    else
        default = ExprColumn(Normal, 0.0, 1.0)
        configured = _sb_vector_priors(generic, :beta,
                                       Any[something(p, default) for p in priors]; mod)
        push!(stmts, Expr(:call, :~, col_name, _sb_configured_prior_call(
            configured, :x => idx_name, :n_levels => n_name)))
    end
end


# The latent-axis submodel of each `orthogonal_to=` value.
_sb_hsgp_latent_submodel(::Nothing) = :_sb_hsgp_latent
_sb_hsgp_latent_submodel(orthogonal::Symbol) = _sb_hsgp_latent_submodel(Val(orthogonal))
_sb_hsgp_latent_submodel(::Val{:linear}) = :_sb_hsgp_latent_orthogonal
_sb_hsgp_latent_submodel(::Val{:intercept}) = :_sb_hsgp_latent_centered

# A Matérn kernel's submodel is its squared-exponential sibling's with the
# Matérn spectral density (the StanBlocks extension's `_sb_hsgp_matern_spectrum`),
# named `<sibling>_matern`; the smoothness `nu` is its one extra input.
# A kernel chosen by data (`cov = cov_by(…)`, decision 0a7g2lw) takes the
# sibling's `<sibling>_kernel` variant whichever kernel its code selects.
_sb_hsgp_spectrum_submodel(name::Symbol, cov::Symbol, choice=nothing) =
    choice !== nothing ? Symbol(name, :_kernel) :
    cov === :exp_quad ? name : _brm_hsgp_matern(cov) ? Symbol(name, :_matern) :
    error("sbimpl: internal error — HSGP spectrum `$(repr(cov))` has no submodel")
# `nu` is the static datum `key`, so the three Matérn kernels share one Stan
# program (user principle `0ikeidi`); the term's formula fixes it, and a replay
# keeps it. A kernel chosen by data also passes its family (1 squared
# exponential, 2 Matérn, 3 periodic) as the static datum `kernel_key`, and `nu`
# is Matérn 1/2's for a non-Matérn kernel, which does not read it.
function _sb_hsgp_spectrum_inputs!(data, cov::Symbol, key::Symbol;
                                   choice=nothing, kernel_key=nothing)
    if choice !== nothing
        kernel_key === nothing && error(
            "sbimpl: internal error — a data-chosen HSGP kernel needs its family's key")
        data[key] = _brm_hsgp_matern(cov) ? _brm_hsgp_matern_nu(cov) : 0.5
        data[kernel_key] = cov === :periodic ? 3 : _brm_hsgp_matern(cov) ? 2 : 1
        _sb_record_static!(data, key)
        _sb_record_static!(data, kernel_key)
        return (; kernel=kernel_key, nu=key)
    end
    _brm_hsgp_matern(cov) || return (;)
    data[key] = _brm_hsgp_matern_nu(cov)
    _sb_record_static!(data, key)
    (; nu=key)
end
# Its preprocessing record names a Matérn kernel; a squared-exponential record
# stays as it was, and replay reads its absence as `:exp_quad`. A data-chosen
# kernel's record names the selected one and keeps the listed kernels and the
# code (`kernels`, `code`).
_sb_hsgp_spectrum_const(cov::Symbol, choice=nothing) =
    choice !== nothing ? (; cov, kernels=choice.kernels, code=choice.code) :
    cov === :exp_quad ? (;) : (; cov)


# `cor=multigroup(coordinates, lambda; k)`: `beta` is the `k^D x n_basis`
# standardized weights on the inducing grid, and each basis column's level
# weights come from the coordinate coherence of that frequency
# (`brm_hsgp_multigroup_coordinate_weights`, src/rk_statistical.jl).
const _SB_MULTIGROUP_COORDINATE_WEIGHTS = :(brm_hsgp_multigroup_coordinate_weights(
    beta, omega2, rho, coordinates_level, center_level, scale_level, lambda_level,
    k_level, method_level))

# `multigroup(coordinates, lambda; method = :inducing, inducing = (ux, uy))`:
# `beta` is one row of standardized weights per free inducing position
# (`brm_hsgp_multigroup_inducing_weights`, src/rk_statistical.jl).
const _SB_MULTIGROUP_INDUCING_WEIGHTS = :(brm_hsgp_multigroup_inducing_weights(
    beta, omega2, rho, coordinates_level, positions_level, lambda_level))

# ---- releveled `factor(x; ref=...)` terms -----------------------------------
#
# A releveled factor lowers to its own block (`x__ref_k`, or `x__ref_<level>`
# for a string level), which names no data column. Its `:factor` and
# `:ranef_factor_dummy` records therefore carry an `_SBFactorSource` as
# `raw_ref`: the block, the data column it codes and its reference, so replay
# re-codes the new frame's column exactly as lowering coded the training one
# (the `:population_factor_dummy` rule, whose record carries the same source
# and reference). A factor whose block is its column keeps that column name.
struct _SBFactorSource
    block::Symbol
    source::Symbol
    ref::Union{Int,String}
    # The code an integer reference is swapped with (`_brm_integer_factor_base`).
    base::Int
end
_SBFactorSource(block, source, ref) = _SBFactorSource(block, source, ref, 1)

# Values with an explicit level order, which the categorical pipeline reads
# through `_brm_fit_levels` like a `CategoricalVector`'s declared levels.
abstract type _SBLeveledVector{T} <: AbstractVector{T} end
Base.size(x::_SBLeveledVector) = size(x.values)
Base.getindex(x::_SBLeveledVector, i::Int) = x.values[i]
Base.IndexStyle(::Type{<:_SBLeveledVector}) = IndexLinear()
_brm_fit_levels(x::_SBLeveledVector) = x.levels

# The column a releveled factor term lowers to: integer levels with the
# reference swapped into level 1, or string values whose level order puts the
# reference first, together with the source its records replay from.
struct _SBReleveledFactor{T,V<:AbstractVector{T},L<:AbstractVector} <: _SBLeveledVector{T}
    values::V
    levels::L
    source::_SBFactorSource
end

# A frozen re-emission's view of a releveled factor's data column: the replay
# rows over the FITTED level set, so lowering validates the reference and names
# the block against the fit, not against the levels the replay rows happen to
# carry (one new subject carries one level). See `_sb_fit_factor_levels`.
struct _SBFittedLevels{T,V<:AbstractVector{T},L<:AbstractVector} <: _SBLeveledVector{T}
    values::V
    levels::L
end
_brm_is_categorical_data(raw::_SBFittedLevels) = _brm_is_categorical_data(raw.values)
_brm_is_string_categorical_data(raw::_SBFittedLevels) = _brm_is_string_categorical_data(raw.values)

# `factor(x; ref=k)` on integer levels swaps level `k` with the lowest code
# (`_brm_integer_factor_base`), so the treatment coding's first level, the
# reference, is `k`. An integer-leveled `CategoricalVector` codes its unwrapped
# values.
_sb_integer_factor_values(raw::CA.CategoricalVector) = Int.(CA.unwrap.(raw))
_sb_integer_factor_values(raw) = raw
_sb_relevel_codes(raw::AbstractVector{<:Integer}, ref::Integer, base::Integer) =
    ref == base ? raw : Int[_brm_relevel_code(r, ref, base) for r in raw]

# The sorted string levels with `ref` swapped into first place, the order a
# string `factor(...)` codes; `source` names the column in the errors.
function _sb_string_factor_levels(fit::AbstractVector, ref, source::Symbol)
    ref isa AbstractString || error(
        "sbimpl: `factor($source; ref=...)` on string data names the " *
        "reference by its level value, got $(repr(ref))")
    levels = collect(fit)
    k = findfirst(isequal(ref), levels)
    isnothing(k) && error(
        "sbimpl: `factor($source; ref=$(repr(ref)))` ref is not an " *
        "observed level (levels $(repr(levels)))")
    levels[1], levels[k] = levels[k], levels[1]
    levels
end

# The `raw_ref` of a categorical block's record, from its lowered values.
_sb_factor_replay_ref(raw::_SBReleveledFactor, _block::Symbol) = raw.source
_sb_factor_replay_ref(_raw, block::Symbol) = block

# The block a categorical record codes, and a replay frame's values for it in
# the coding the record's levels use.
_sb_factor_block(raw_ref::Symbol) = raw_ref
_sb_factor_block(raw_ref::_SBFactorSource) = raw_ref.block
_sb_factor_replay_values(raw_ref::Symbol, df) = _brm_df_column(df, raw_ref)
_sb_factor_replay_values(raw_ref::_SBFactorSource, df) =
    _sb_factor_replay_values(raw_ref, raw_ref.ref, _brm_df_column(df, raw_ref.source))
function _sb_factor_replay_values(raw_ref::_SBFactorSource, ref::Int, raw)
    values = _sb_integer_factor_values(raw)
    values isa AbstractVector{<:Integer} || error(
        "sbimpl: reprocess: `factor($(raw_ref.source); ref=$ref)` requires " *
        "integer-coded categorical data, got $(typeof(raw))")
    _sb_relevel_codes(values, ref, raw_ref.base)
end
_sb_factor_replay_values(_raw_ref::_SBFactorSource, ::String, raw) =
    _brm_factor_values(raw)

# A fresh replay (`freeze_constants=false`) re-derives the level set in the
# coding the record's levels use: sorted codes, or sorted strings with the
# reference first.
_sb_factor_refit_levels(_raw_ref::Symbol, values) = _brm_fit_levels(values)
_sb_factor_refit_levels(raw_ref::_SBFactorSource, values) =
    _sb_factor_refit_levels(raw_ref, raw_ref.ref, values)
function _sb_factor_refit_levels(raw_ref::_SBFactorSource, ref::Int, values)
    levels = _brm_fit_levels(values)
    first(levels) == raw_ref.base || error(
        "sbimpl: reprocess: `factor($(raw_ref.source); ref=$ref)` ref is not the first " *
        "level of a fresh fit on the new data; build the model from the new data")
    levels
end
_sb_factor_refit_levels(raw_ref::_SBFactorSource, ref::String, values) =
    _sb_string_factor_levels(_brm_fit_levels(values), ref, raw_ref.source)

# A frozen re-emission lowers every `factor(x; ref=...)` term over the level set
# the fit coded `x` with, read off its categorical records: lowering checks the
# reference against that set and names a string block from it. Every other node
# is rebuilt unchanged by the shared rebind map (the `_BRMConstantSubstitution`
# pattern). `levels` maps a data column to its sorted fitted levels;
# `conflicts` names a column whose records disagree, refused only where a
# releveled factor would read it.
struct _SBFittedFactorLevels <: _BRMRebindPass
    levels::Dict{Symbol,AbstractVector}
    conflicts::Dict{Symbol,String}
    rebuilt::_BRMRebuiltDeclarations
end

_sb_factor_source_column(raw_ref::Symbol) = raw_ref
_sb_factor_source_column(raw_ref::_SBFactorSource) = raw_ref.source
_sb_factor_record_levels(e::PreprocEntry) =
    e.kind === :factor ? e.const_ : e.const_.levels
# A record's levels in the source column's own values, sorted: an integer
# relevel's codes swap back (the swap is its own inverse). A bare
# `CategoricalVector` column records its `CategoricalValue` levels.
_sb_level_value(x::CA.CategoricalValue) = CA.unwrap(x)
_sb_level_value(x) = x
_sb_factor_source_level(_raw_ref::Symbol, level) = _sb_level_value(level)
_sb_factor_source_level(raw_ref::_SBFactorSource, level) =
    raw_ref.ref isa String ? _sb_level_value(level) :
    _brm_relevel_code(_sb_level_value(level), raw_ref.ref, raw_ref.base)
_sb_fitted_source_levels(_raw_ref::Symbol, levels) = sort(map(_sb_level_value, levels))
_sb_fitted_source_levels(raw_ref::_SBFactorSource, levels) =
    _sb_fitted_source_levels(raw_ref, raw_ref.ref, levels)
_sb_fitted_source_levels(raw_ref::_SBFactorSource, ref::Int, levels) =
    sort(_sb_relevel_codes(collect(levels), ref, raw_ref.base))
_sb_fitted_source_levels(_raw_ref::_SBFactorSource, ::String, levels) =
    sort(collect(levels))

function _sb_fit_factor_levels(brmi::BRMI, frozen)
    levels = Dict{Symbol,AbstractVector}()
    conflicts = Dict{Symbol,String}()
    for (key, e) in frozen
        # A categorical operand of an interaction records each indicator.
        e.kind in (:factor, :ranef_factor_dummy, :population_factor_dummy) || continue
        source = _sb_factor_source_column(e.raw_ref)
        fitted = e.kind === :population_factor_dummy ? _brm_dummy_source_levels(e.const_) :
            _sb_fitted_source_levels(e.raw_ref, _sb_factor_record_levels(e))
        known = get!(levels, source, fitted)
        isequal(known, fitted) || (conflicts[source] =
            "sbimpl: frozen replay: categorical records of column `$source` " *
            "disagree on its fitted levels ($(repr(known)) and, at `$key`, " *
            "$(repr(fitted))), so `factor($source; ref=...)` has no single " *
            "fitted level set to replay over")
    end
    isempty(levels) && return brmi
    _brm_rebind_brmi(brmi, _SBFittedFactorLevels(levels, conflicts,
        _BRMRebuiltDeclarations()))
end

function _brm_rebind_value(x::NamedColumn, s::_SBFittedFactorLevels)
    payload = parent(x)
    payload isa Union{DataColumn,MissingColumn} && return x
    _brm_rebuild_declaration(x, s, s.rebuilt)
end
function _brm_rebind_value(x::ExprColumn{typeof(factor)}, s::_SBFittedFactorLevels)
    args, kwargs = getargs(x), getkwargs(x)
    inner = length(args) == 1 && haskey(kwargs, :ref) ? _as_named_column(only(args)) : nothing
    backing = isnothing(inner) ? nothing : _as_data_column(parent(inner))
    levels = isnothing(backing) || !(parent(backing) isa AbstractVector) ? nothing :
        get(s.levels, name(inner), nothing)
    isnothing(levels) && return invoke(_brm_rebind_value, Tuple{ExprColumn,Any}, x, s)
    haskey(s.conflicts, name(inner)) && error(s.conflicts[name(inner)])
    fitted = _SBFittedLevels(_sb_fitted_values(parent(backing)), levels)
    ExprColumn(factor, NamedColumn(name(inner), DataColumn(fitted)); kwargs...)
end
# Constants are resolved from their own records; their inputs are not factors.
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_SBFittedFactorLevels) = x
_sb_fitted_values(raw::_SBFittedLevels) = raw.values
_sb_fitted_values(raw) = _brm_factor_values(raw)

# Random-effect group coding has the same frozen-level geometry as `factor`,
# but deserves its own diagnostic: the missing coordinate is a fitted group
# effect, not a treatment contrast.  Keep this separate from `_brm_apply_levels`
# so an unseen group cannot be misreported as a factor-level problem.
function _sb_apply_group_levels(levels, raw::AbstractVector, group::Symbol)
    values = _brm_group_values(raw)
    lm = Dict(l => i for (i, l) in enumerate(levels))
    idx = Vector{Int}(undef, length(values))
    for (row, level) in enumerate(values)
        haskey(lm, level) || error(
            "sbimpl: reprocess: random-effects grouping column `$group` has " *
            "unseen level `$(level)` at row $row (training levels: " *
            "$(collect(levels))). The fitted model has no random-effect " *
            "coordinate for that level. Rebuild for a new population, or use " *
            "only fitted groups for frozen replay.")
        idx[row] = lm[level]
    end
    idx
end

# The replay input of an HSGP record: its axes and, for a `rows=` term, the
# replay data's mask column (decision 1fk9b29).
function _sb_hsgp_replay_input(df, e; allow_empty::Bool)
    source = get(e.const_, :rows_source, nothing)
    names = e.raw_ref isa Symbol ? (e.raw_ref,) : Tuple(e.raw_ref)
    mask = isnothing(source) ? nothing : _brm_hsgp_row_mask(
        _brm_df_column(df, source), length(_brm_df_column(df, first(names))), source)
    bound = get(e.const_, :floor_upper, nothing)
    upper = isnothing(bound) ? nothing : _brm_data_value(_brm_rebind_value(
        get(bound, :source, bound.upper), df))
    (; axes=_sb_gp_axes_from_df(df, e.raw_ref, :hsgp; allow_empty, mask), mask,
       floor_upper=upper)
end

# GP input helpers. Both public terms accept one-or-more raw real-valued axes
# and lower them to an N x d matrix. Keeping the raw column names in the
# preprocessing record lets `reprocess` rebuild that matrix on new data.
function _sb_gp_axes(label::Symbol, args::Tuple)
    isempty(args) && error("sbimpl: `$label(x...)` expects at least one positional axis")
    names = Symbol[]
    axes = Vector{Float64}[]
    for a in args
        n, raw = _sb_inner_data(label, a)
        v = collect(Float64, _sb_real_vec(label, n, raw))
        isempty(v) && error("sbimpl: `$label($n)` cannot use an empty axis")
        all(isfinite, v) || error("sbimpl: `$label($n)` requires finite values")
        push!(names, n)
        push!(axes, v)
    end
    n = length(first(axes))
    all(v -> length(v) == n, axes) || error(
        "sbimpl: `$label(x...)` axes must have equal lengths (got $(length.(axes)))")
    Tuple(names), Tuple(axes)
end

function _sb_prepare_mm(raw_groups::Tuple, raw_weights, normalize::Bool;
                        levels=nothing,
                        group_names=ntuple(i -> Symbol(:group_, i), length(raw_groups)),
                        weight_names=nothing)
    _brm_prepare_mm(
        raw_groups, raw_weights, normalize;
        levels, group_names, weight_names, prefix="sbimpl")
end

function _sb_hsgp_periodic_frozen_check(data, key, names, K::Integer,
                                        period::Real, options)
    frozen = _sb_frozen_preproc_entry(data, key, :hsgp, names)
    isnothing(frozen) && return nothing
    const_ = frozen.const_
    (get(const_, :cov, :exp_quad) === :periodic && const_.K == K &&
     const_.period == period &&
     get(const_, :anchor, nothing) == options.anchor &&
     get(const_, :rows_source, nothing) === _sb_hsgp_rows_source(options)) || error(
        "sbimpl: resample replay: fitted periodic HSGP configuration for " *
        "`$key` no longer matches the re-emitted formula")
    nothing
end



# ==============================================================================
# SBBRMI: walk a BRMI, emit a SlicModel whose body references raw data columns
# by name. Scope for phase 1: population fixed effects + Normal likelihood.
# Ranefs / categorical / non-Normal likelihoods error out clearly.
#
# Design contract: data columns are referenced in the emitted expression by
# their formula names. `hcat(rep_vector(1., n), a, c1)` builds the design
# matrix inside Stan at runtime, so changing the data size (= length of the
# vectors) does not require recompiling the Stan model. StanBlocks' activity
# analysis routes each statement to the right Stan block (data / transformed
# data / parameters / model).
# ==============================================================================

# A covariate-resample re-emission lowers the new-data BRMI to obtain its Stan
# body (a fresh group resample does too, unfrozen; a frozen group resample
# re-emits the fitted BRMI itself).  Frozen replay must
# make fitted transform constants available to that lowering pass: otherwise
# an eager constructor-time fit can reject perfectly valid prediction data
# before `reprocess` gets a chance to apply the training constants (notably an
# HSGP axis that is constant only on the future schedule).  Keep the frozen
# inputs separate from the entries recorded by this pass so the shape
# comparison in `_sb_resample_preproc` remains meaningful.

struct _SBPreprocContext
    recorded::Dict{Symbol,PreprocEntry}
    frozen::Any
end

# Reserved side-channel key: during construction the emitters record into
# `data[_SB_PREPROC_KEY]`; the constructor pops it BEFORE building the SlicModel
# so it never reaches Stan's data dict. Filtered in `_sb_any_data_symbol`'s
# last-resort fallback so a data-iterating helper can never mistake it for a
# column while present.
const _SB_PREPROC_KEY = :__preproc__

# Reserved side-channel key: the constructor stashes validated hyper-predictor
# plans here so the owning term's emitter can lower them; popped before the
# `SlicModel` like every other side-channel. Rebuilt from `brmi` on every
# construction. Frozen replay re-emission must keep these plans visible to
# term sites — that leg belongs to the lowering work (B2), not the
# validation/threading work (B1).
const _SB_HYPER_PLANS_KEY = :__sb_hyper_plans__

_sb_record_preproc!(data, key::Symbol, entry::PreprocEntry) = begin
    pp = get(data, _SB_PREPROC_KEY, nothing)
    pp === nothing && return nothing   # recording disabled (defensive)
    pp isa _SBPreprocContext && (pp = pp.recorded)
    pp[key] = entry
    nothing
end

# Claims `label` for the column the term of `kind` over `raw_ref` computes. The
# Stan data holds one value per name, so a name the model already uses, or that
# another term computes otherwise, would silently stand for both. Predictors
# that share a term share its column. Call this before recording the column.
function _sb_claim_generated_name!(data, label::Symbol, kind::Symbol, raw_ref)
    raw_ref isa NamedColumn && name(raw_ref) === label && return nothing
    label in get(data, _SB_COMPONENT_NAMES_KEY, ()) && _brm_generated_name_taken(
        "sbimpl", label, _brm_generated_term(kind, raw_ref))
    records = get(data, _SB_PREPROC_KEY, nothing)
    records isa _SBPreprocContext && (records = records.recorded)
    held = isnothing(records) ? nothing : get(records, label, nothing)
    isnothing(held) && return nothing
    (held.kind, _brm_term_key(held.raw_ref)) == (kind, _brm_term_key(raw_ref)) ||
        _brm_generated_name_shared("sbimpl", label, _brm_generated_term(kind, raw_ref))
    nothing
end

# The fitted preprocessing records a frozen re-emission builds from, or
# `nothing` for an ordinary construction.
_sb_frozen_preproc(data) = let ctx = get(data, _SB_PREPROC_KEY, nothing)
    ctx isa _SBPreprocContext ? ctx.frozen : nothing
end

# Scratch data for coefficient and group-margin queries that use the
# emitter's own column builders.
# A frozen re-emission names its columns from the same fitted records the
# emitter reads, so a replay frame with one subject or a subset of levels never
# refits `zscale(x)` or re-derives a `mo(c)` level set here.
function _sb_label_scratch(frozen_preproc)
    scratch = Dict{Symbol,Any}()
    isnothing(frozen_preproc) || (scratch[_SB_PREPROC_KEY] =
        _SBPreprocContext(Dict{Symbol,PreprocEntry}(), frozen_preproc))
    scratch
end

function _sb_frozen_preproc_entry(data, key::Symbol, kind::Symbol, raw_ref)
    ctx = get(data, _SB_PREPROC_KEY, nothing)
    ctx isa _SBPreprocContext || return nothing
    entry = get(ctx.frozen, key, nothing)
    isnothing(entry) && return nothing
    (entry.kind === kind && _sb_same_raw_ref(entry.raw_ref, raw_ref)) || error(
        "sbimpl: resample replay: fitted preprocessing record `$key` no longer " *
        "matches the re-emitted `$kind` term")
    entry
end

# The fitted value of a `constant(...)` declaration during replay, or `nothing`
# when this construction is not a replay of a fit that recorded it.
function _sb_fitted_constant(data, key::Symbol, source)
    entry = _sb_frozen_preproc_entry(data, key, :constant, source)
    isnothing(entry) ? nothing : entry.const_.value
end

function _sb_record_group_index!(data, idx_key::Symbol, n_groups_key::Symbol,
                                 group::Symbol, raw::AbstractVector)
    # A separate block can read the very same index. Its values have just
    # been checked, and replay still needs the joined block's other columns.
    isnothing(_sb_joint_group_record(data, idx_key)) || return
    levels = _brm_fit_levels(raw)
    _sb_record_preproc!(data, idx_key, PreprocEntry(
        :group_index, (; levels, n_groups_key), group, true))
end

# A stratified `gr(g, by=b)` index also records `b`'s strata and each level's
# stratum, so a replay codes its rows into the fitted levels and keeps every
# level in its fitted stratum.
function _sb_record_group_index!(data, keys::NamedTuple, group::Symbol, by::Symbol,
                                 raw::AbstractVector, by_raw::AbstractVector,
                                 stratum_idx::AbstractVector{Int})
    _sb_record_preproc!(data, keys.idx_name, PreprocEntry(:group_index,
        (; levels=_brm_fit_levels(raw), n_groups_key=keys.n_name, by,
           strata=_brm_fit_levels(by_raw), stratum_idx=collect(stratum_idx),
           stratum_idx_key=keys.s_idx_name, n_strata_key=keys.n_strata_name),
        group, true))
end

# Model-shape data that do not depend on dataframe rows (for example the
# number of columns in a shared `|ID|` bucket and its per-formula column
# selectors) must survive replay verbatim.  Recording them explicitly keeps
# `reprocess` fail-closed for every other unexplained derived datum.
_sb_record_static!(data, key::Symbol) =
    _sb_record_preproc!(data, key, PreprocEntry(:static, deepcopy(data[key]), nothing, true))

# Re-materialise a column-node tree (NamedColumn / ExprColumn) against a fresh
# DataFrame `df`, mirroring `_sb_materialize_vec` but resolving raw-data leaves
# from `df` instead of the BRMI's training-bound DataColumns. Used by `reprocess`
# for zscale/center/standardize inners and the protect/implicit-fn fallback.
_sb_rematerialize_vec(x::Number, _df) = x
_sb_rematerialize_vec(x::NamedColumn, df) = _brm_df_column(df, name(x))
_sb_rematerialize_vec(x::Union{ExprColumn,_BRMIndexedSource}, df) =
    _brm_replay_expression(x, key -> _brm_df_column(df, key))
_sb_rematerialize_vec(x, _df) = error(
    "sbimpl: reprocess: cannot re-materialise $(typeof(x)) against the new DataFrame")

function _sb_gp_axes_from_df(df, raw_ref, label::Symbol; allow_empty::Bool=false,
                             mask=nothing)
    names = raw_ref isa Symbol ? (raw_ref,) : Tuple(raw_ref)
    axes = ntuple(length(names)) do j
        v = _brm_axis_values(_brm_df_column(df, names[j]), mask,
                             "sbimpl: reprocess: `$label($(names[j]))`")
        isempty(v) && !allow_empty && error(
            "sbimpl: reprocess: `$label($(names[j]))` cannot use an empty axis")
        all(isfinite, v) || error(
            "sbimpl: reprocess: `$label($(names[j]))` requires finite values")
        v
    end
    n = length(first(axes))
    all(v -> length(v) == n, axes) || error(
        "sbimpl: reprocess: `$label(x...)` axes must have equal lengths (got $(length.(axes)))")
    axes
end

"""
    SBBRMI(brmi::BRMI; mod=@__MODULE__, cv_groups=Set{Symbol}(),
           centered_groups=Set{Symbol}(), total_groups=(),
           s2z_groups=(), s2z_rho=nothing, s2z_coordinates=:contrasts,
           held_out=()) -> SBBRMI

StanBlocks backend: walks `brmi`, emits a `StanBlocks.SlicModel`, and
materialises the data dict. Pass `mod` if you're constructing the model
from a module other than `BayesianRegressionModels` so SLIC's symbol
resolver finds your locally-defined submodels.

Random-effect blocks use the standard (non-centered) parametrization by
default. For groupings whose blocks the data identify strongly or unevenly, use
S2Z (`s2z_groups`, `s2z_rho`, below) with WarmupHMC adaptive centering
(`adaptive_centering_problem`).

`total_groups` requests exact total coefficients instead (default `()`, none).
`total_groups=:auto` integrates matching population coefficients into group
totals when the exact Gaussian conditional construction is available: one
grouping structure per predictor, independent random-effect margins, and
Normal, Flat, or Student-t population priors (Student-t uses its exact Gaussian
scale mixture), whose arguments read only numbers and data; those values enter
the program as data. Unmatched fixed effects and `offset(...)` terms remain
explicit summands. Original population coefficients and deviations are recovered in
generated quantities; inspect [`total_effect_blocks`](@ref). Naming a group
explicitly requires every block of that group to be eligible and errors
otherwise, naming each predictor whose block would stay conventional and why.
`total_groups=[:g => [:b]]` (or `:g => :b`) requests only `b`'s block on `g`;
entries mix, as in `[:subject, :g => [:b, :c]]`. `:auto` keeps the whole model
conventional when any block must stay conventional. Scale priors may be any
supported family on the positive half-line, or one of them truncated at zero
with no upper bound. Correlated, crossed, stratified, multi-membership and R2D2
blocks are never totals.

`s2z_groups` is an opt-in collection of grouping-factor names (default `()`,
disabled) emitted in the posterior-preserving sum-to-zero parameterization:
J-1 free orthonormal contrast coordinates per coefficient with a fixed
projected partial map, exact Gaussian marginalization of the omitted block
means into the sampled population coefficients `theta`, and generated
recovery quantities. `s2z_rho` is required whenever `s2z_groups` is nonempty
(no public default yet): a scalar in [0,1], one weight per coefficient, or a
J-by-K matrix (0 = noncentered contrasts, 1 = centered), applied to every S2Z
predictor; or `predictor => weights` pairs, one per S2Z predictor, when
predictors on the grouping need different weights, e.g.
`s2z_rho = [:mu => [1, 1, 1, 0], :sigma => 1.0]`. Pairs must name every
sampled S2Z predictor and no other. WarmupHMC's `adaptive_centering_problem`
adapts the weights online, starting from these. First scope is scalar independent
blocks with J >= 2, fully matched population design and Flat/Normal
population priors, one S2Z grouping per predictor; anything else errors
loudly. The predictor's other groupings (crossed, nested or `|ID|`) and direct
terms (`hsgp`, categorical blocks, ...) stay ordinary terms. Inspect
[`s2z_effect_blocks`](@ref). S2Z groups are excluded from totals and cannot
overlap `centered_groups` or `cv_groups`. S2Z applies to the blocks
an observed likelihood reaches: a predictor that none reaches (its response
omitted from the data, for example) keeps its block of the grouping
conventional, re-drawn in generated quantities, while the grouping stays S2Z
on every other predictor.

`s2z_coordinates=:groups` instead samples J group coordinates per coefficient:
independent `s_j ~ N(0, tau^(2c_j))` cells with deviations
`tau * (w - mean(w))`, `w = s ./ tau.^c`. The extra dimension `mean(w)` is an
independent auxiliary that leaves the posterior unchanged. There `s2z_rho` is
each group's power-interpolation centeredness `c` (default `0`), and every
group is one scalar cell for `adaptive_centering_problem`.
!!! warning "Deprecated"
    `:groups` is unrequested and unvalidated, kept working only pending
    further exploration/research; prefer the default `:contrasts`.

`cv_groups` is an opt-in set of grouping-factor names (e.g. `[:subject]`)
whose per-group random effect should be emitted with **cv-contagious
sizing** -- the std-normal draw is sized from `maximum(<g>_idx)` instead of
the standalone data scalar `n_<g>`, so marking the group index with
`maybecv(:<g>_idx)` at trace time flips that RE to a generated-quantities
population re-draw (leave-all-out / out-of-sample). This is used when
generating a CV model artifact; the default (empty `cv_groups`) sizes the
same submodel from `n_<g>` and leaves the RE a fitted parameter. There are no
separate `_cv` submodels — the size expression passed at the call site is the
entire difference. Plain `(… | g)` ranefs and cross-formula `(… |ID| g)`
buckets are both supported; stratified `gr(g, by=b)` errors if opted-in.

`centered_groups` is an opt-in set of grouping-factor names whose per-group
random effect should be emitted in the **centered** parameterization -- the
per-group effect itself is the sampled parameter, with the covariance as its
prior (`bc ~ multi_normal_cholesky(0, diag_pre_multiply(tau, L))`). Naming a
group here explicitly selects conventional centered deviations and excludes
it from automatic totals. Other conventional blocks use noncentered draws.
Plain
`(… | g)` ranefs and `(… |ID| g)` buckets are supported; stratified
`gr(g, by=b)` is not.

The two sets are **mutually exclusive per group**: a centered block's sampled
parameter is the per-group effect itself, and no available spelling of that
can carry a cv taint in its size, so `SBBRMI` rejects a group named in both
rather than silently emitting an in-sample block. Note also that centered and
non-centered emissions use different unconstrained coordinates, so fitted
draws are not interchangeable between them.

`held_out` names one response or a collection of responses — a strict
subset. Holding out every observation is refused: there would be nothing to
fit, and held-out likelihoods are not the prior mechanism. Each named
observation is emitted through StanBlocks' cv activity analysis, the
given-a-fit transformation: its likelihood is removed while its predictive
draw remains in generated quantities, and every parameter it reads — even one
only it reads — stays a parameter, so a fit's draws supply them. It is not a
fit that ignores the response: to not condition on a response (say a PK-only
fit of a joint PK/QT model), omit its column from the data instead, and
everything no remaining likelihood reaches moves to generated quantities.
Names resolve against both top-level responses and data-backed observations
inside `kernel(...)` cells. For prior draws, keep the model identical and omit
the response column from the data — the program lowers to generated quantities
automatically.

`held_out` takes no per-row masks. To fit on some rows of a response, build
the model on those rows only and predict or score the others by replaying the
fit's draws onto the full data with [`reprocess`](@ref).

Formula statements `sd(:, ID) ~ Exponential(scale)` and
`cor(:, ID) ~ LKJCholesky(K, eta)` configure a shared `|ID|` block.
An SD statement can instead select one emitted margin with
`sd(predictor, ID, coefficient)`, or every margin one predictor contributes
with `sd(predictor, ID)`. See [`ranefcoefnames`](@ref) for the authoritative
ordered addresses. A block written without an ID, `(… | g)` or `(… || g)`, is
addressed by its grouping column instead (`sd(:, g)`, `sd(lp, g, x)`,
`cor(lp, g)`); it then lowers as the generated `|lp__g|` block (the `k`-th `||`
term as `|lp__g__nocor__k|`), and that ID is what this backend's `parent`, its
descriptor and [`brm_start`](@ref) show. Omitted statements retain historical
defaults; Julia's Exponential scale is converted to Stan's rate.

Use [`stan_code`](@ref) to extract the transpiled Stan source. For
sampling, load `StanBlocks` and call `stan_instantiate` on the backend: its
`StanBlocks.StanTarget` implements `LogDensityProblems`.

```julia
brmi  = @brm df (y ~ 1 + a + (1|g))
sbbrmi = SBBRMI(brmi)
src   = stan_code(sbbrmi)
```
"""
struct SBBRMI{P<:BRMI, M, D<:AbstractDict, PP<:AbstractDict, HO<:AbstractSet{Symbol}, B<:AbstractDict, S<:BRMI}
    parent::P
    model::M
    data::D
    preproc::PP
    held_out::HO
    bindings::B
    # The BRMI the caller passed, before prior-address resolution
    # (`brm_source`). A rebuild around the same model forwards it.
    source::S
end

# Preserve the historical positional constructor used by downstream code that
# rebuilds an SBBRMI around the same emitted body/data. Public hold-out state is
# attached by the keyword constructor below; an explicit four-argument rebuild
# retains the historical unmarked metadata contract. Without a source, the
# parent is its own source.
SBBRMI(parent::BRMI, model, data::AbstractDict, preproc::AbstractDict) =
    SBBRMI(parent, model, data, preproc, Set{Symbol}())
SBBRMI(parent::BRMI, model, data::AbstractDict, preproc::AbstractDict,
        held_out::AbstractSet{Symbol}) =
    SBBRMI(parent, model, data, preproc, held_out, Dict{Symbol,NamedTuple}())
SBBRMI(parent::BRMI, model, data::AbstractDict, preproc::AbstractDict,
        held_out::AbstractSet{Symbol}, bindings::AbstractDict) =
    SBBRMI(parent, model, data, preproc, held_out, bindings, parent)

# `SBBRMI(brmi; …)`, the constructor that lowers a BRMI, is the Stan backend's
# (ext/BayesianRegressionModelsStanBlocksExt), which loads with StanBlocks, a
# weak dependency of BRM. Without it this fallback names the package to load.
# A call that reaches it with the extension loaded began before the extension
# did (StanBlocks was loaded during the call), so it retries once in the newest
# world, as BRM's fitting packages do (fitting_extensions.jl).
function SBBRMI(brmi; kwargs...)
    loaded = Base.get_extension(@__MODULE__, :BayesianRegressionModelsStanBlocksExt) !== nothing
    loaded || throw(ArgumentError(
        "SBBRMI is BRM's Stan backend, which needs StanBlocks, a weak dependency of " *
        "BRM. Add it to your environment and load it (`using StanBlocks`)."))
    get(task_local_storage(), :_brm_sbbrmi_retry, false) === true &&
        throw(MethodError(SBBRMI, (brmi,)))
    task_local_storage(() -> Base.invokelatest(SBBRMI, brmi; kwargs...), :_brm_sbbrmi_retry, true)
end

# Bind semantic meaning at emission time. These records are removed from the
# Stan data dictionary and carried with the emitted artifact through replay.
const _SB_BINDINGS_KEY = :__brm_emission_bindings__
const _SB_CELL_FORMULA_BINDINGS_KEY = :__brm_cell_formula_bindings__
const _SB_THRESHOLD_LOCATED_KEY = :__brm_threshold_located__
# Raw grouping columns the ranef pass replaced by a dense index, each with the
# value it removed (see `_sb_note_group_column!`). Settled once emission is
# complete by `_sb_settle_group_columns!`.
const _SB_GROUP_COLUMNS_KEY = :__brm_group_columns__
# Row count of each `mi(...)` column, which never reaches the Stan data as
# itself (see `_sb_observation_extent!`).
const _SB_SKIPPED_ROWS_KEY = :__brm_skipped_rows__
# Record fields whose member groupings a resample re-emission sizes by their
# replay levels (`_sb_collection_cell!`): `resample_groups` naming a field a
# member groups its own effects by (`hsgp(...; by = entry.time_subject)`).
const _SB_MEMBER_CV_KEY = :__brm_member_cv_groups__
# Free names the model reads that are a cell's non-collected indexed output
# (`_brm_kernel_output_reads`): another cell may slice such a name like a
# collected output.
const _SB_KERNEL_OUTPUT_READS_KEY = :__brm_kernel_output_reads__
# Each kernel's simplex latents whose concentration the model samples
# (`_brm_stick_cells`): its cell declares them in the stick frame.
const _SB_STICK_CELLS_KEY = :__brm_stick_cells__
function _sb_record_binding!(data, key, role, logical; family=nothing, metadata...)
    bindings = get(data, _SB_BINDINGS_KEY, nothing)
    isnothing(bindings) || (bindings[key] = (; role, logical, family, metadata...))
    nothing
end

# The carrier of one formula occurrence of a structured term on `target`. The
# descriptor resolves a term to its carrier from these fields alone
# (`_brm_term_owners`), so they must tell apart every carrier one predictor
# emits for the same term:
# - `term_scope`: `:population` for a summand of the predictor itself,
#   `:group` for a column inside a random-effect block, whose design the
#   `|ID|` bucket prepass can emit before any population term;
# - `term_occurrence`: which repeat of `term_key` in that scope, counted in
#   emission order. A predictor emits its population and direct terms in
#   formula order, and the terms sharing a key are all of one kind, so for
#   `:population` this is the term's rank among its formula's repeats
#   (`a ~ mo(g) + mo(g)`; snag brm-descriptor-r-2331ddd1).
function _sb_record_term_binding!(data, key, target, term; scope::Symbol=:population,
                                  metadata...)
    bindings = get(data, _SB_BINDINGS_KEY, nothing)
    isnothing(bindings) && return nothing
    term_key = _brm_term_full_key(term)
    occurrence = 1 + count(bindings) do (other, b)
        other !== key && get(b, :term_predictor, nothing) === target &&
            get(b, :term_key, nothing) === term_key &&
            get(b, :term_scope, nothing) === scope
    end
    _sb_record_binding!(data, key, :parameter, key; term_key, term_predictor=target,
                        term_scope=scope, term_occurrence=occurrence, metadata...)
end


"""
    parent(sb::SBBRMI) -> BRMI

Return the [`BRMI`](@ref) model that `sb` lowered. This is the public, stable
accessor for an `SBBRMI`'s underlying model; prefer it over the `sb.parent`
field, which is an implementation detail.
It is the BRMI `sb` was built from after prior-address resolution
(`optional(...)` priors, grouping-column addresses); [`brm_source`](@ref)
returns that BRMI exactly as passed.

The introspection accessors [`structure_of`](@ref) and [`priors_of`](@ref) also
accept an `SBBRMI` directly (unwrapping through this accessor), so a consumer
holding only the emitted model never has to reach for the wrapped `BRMI`.
"""
Base.parent(sb::SBBRMI) = sb.parent
brm_source(sb::SBBRMI) = sb.source

# Accept the emitted `SBBRMI` wrapper directly, so a consumer holding only the
# emitted model (and not the bare `BRMI`) can split it into prior / model views
# without reaching into internals. Both unwrap through the `parent` accessor.
structure_of(sb::SBBRMI) = structure_of(parent(sb))
priors_of(sb::SBBRMI)    = priors_of(parent(sb))

# Resolve formula-level `effect(...) ~ Normal(...)` statements against the
# authoritative population-column labels before emission. The returned vector
# for each LP is aligned 1:1 with `popcoefnames`; `nothing` means retain the
# default Normal(0, 1) for that column.
#
# Resolve only the predictors an address reaches. Non-formulas (for example
# scalar priors) have no cells. A failure to name a formula must reach the
# caller, even for a wildcard prior.
Base.@nospecializeinfer function _sb_effect_prior_overrides(@nospecialize(brmi::BRMI);
        frozen_preproc=nothing, provenance::Bool=false, prepared=false,
        @nospecialize(fitted=nothing))
    specs = effect_priors(brmi)
    isempty(specs) && return Dict{Symbol,Any}()

    lp_names = _sb_population_names(brmi; fitted)
    formula = (prepared || !isnothing(fitted)) ? brmi : _brm_coefficient_formula(brmi)
    resolved = Dict{Symbol,NamedTuple}()
    function addresses(lp)
        get!(resolved, lp) do
            design = isnothing(fitted) ?
                _sb_coefficient_layout(formula, lp; frozen_preproc) : _sb_coefficient_layout(fitted, lp)
            columns = isnothing(design) ? () : design.columns
            cats = isnothing(design) ? () : design.cats
            (; labels=_sb_layout_labels(design), cats=_sb_cat_address_map(cats),
               levels=_sb_cat_level_address_map(cats),
               cells=Dict(e.emitted => e.n_levels for e in cats if e.cellmeans),
               blocks=Dict(e.emitted => e for e in cats),
               positions=_sb_design_block_positions(columns))
        end
    end
    function matches(lp, coefficient)
        a = addresses(lp)
        coefficient in something(a.labels, ()) || haskey(a.cats, coefficient) ||
            haskey(a.levels, coefficient) || haskey(a.positions, coefficient)
    end

    # Every slot is a name or `:`, and `:` means THE DEFAULT: a broader
    # statement is the base layer that a more specific one overrides. So a cell
    # carries the winning expression AND the specificity that won it, and
    # assignment is a comparison rather than a first-writer-wins store.
    # Specificity counts CONCRETE SLOTS, not how many parameters an address
    # happens to reach -- `effect(:, weight)` and `effect(mu, :)` are equally
    # specific and collide on `mu`'s `weight` column, which is the tie error.
    pop_overrides = Dict{Symbol,Vector{Any}}()
    cat_overrides = Dict{Symbol,Dict{Symbol,Any}}()
    _spelling(spec) = _brm_effect_spelling(spec)
    # `slot` is a 0-argument getter / 1-argument setter pair over whichever
    # container owns the cell, so pop columns and categorical blocks share one
    # precedence rule instead of two drifting copies.
    _claim!(get_cell, set_cell!, spec, what; level_address::Bool=false) =
        _brm_claim_effect_prior!(get_cell, set_cell!, spec, what;
                                 prefix="sbimpl", level_address)
    # Claim a whole categorical block: its single shared cell when treatment
    # coded, every per-level cell when cell-mean coded. An elementwise prior
    # gives a treatment block one cell per contrast too.
    function _claim_cat_block!(target, emitted, spec)
        target_cat = get!(cat_overrides, target) do
            Dict{Symbol,Any}()
        end
        n_cells = get(addresses(target).cells, emitted, nothing)
        held = get(target_cat, emitted, nothing)
        if isnothing(n_cells) && !(held isa AbstractVector) &&
           !_brm_is_elementwise(spec.expression)
            _claim!(() -> get(target_cat, emitted, nothing),
                    v -> (target_cat[emitted] = v), spec,
                    "`$target`'s `$emitted` contrast block")
            return
        end
        block = addresses(target).blocks[emitted]
        labels = string.(block.cellmeans ? block.levels : block.levels[2:end])
        isnothing(n_cells) || length(labels) == n_cells || error(
            "sbimpl: internal categorical-block error: `$emitted` has " *
            "$(length(labels)) levels and $n_cells cell means")
        cells = held isa AbstractVector ? held :
            (target_cat[emitted] = Any[held for _ in labels])
        what = isnothing(n_cells) ? "contrast" : "cell mean"
        for (k, element) in enumerate(_brm_effect_elements(spec, labels; prefix="sbimpl"))
            _claim!(() -> cells[k], v -> (cells[k] = v), element,
                    "`$target`'s `$emitted` $what $k")
        end
    end

    for spec in specs
        _brm_validate_population_effect_spec(spec; prefix="sbimpl")

        all_predictors = spec.predictor === _EFFECT_COLON
        all_coefficients = spec.coefficient === _EFFECT_COLON

        if all_predictors
            targets = all_coefficients ? lp_names :
                Symbol[lp for lp in lp_names if matches(lp, spec.coefficient)]
            isempty(targets) && error(
                "sbimpl: `$(_spelling(spec))` matches no population coefficient " *
                "or categorical contrast block in any linear predictor. Inspect " *
                "`popcoefnames(brmi, lp)` for valid labels.")
        else
            targets = Symbol[spec.predictor]
        end

        for target in targets
            info = addresses(target)
            cat_map, labels, interaction_map = info.cats, info.labels, info.positions

            if all_coefficients
                # The default layer for this predictor: every `beta_pop` column
                # and every categorical contrast block it owns. A predictor name
                # the model does not bind is a typo, not an empty layer.
                all_predictors || target in lp_names || error(
                    "sbimpl: `$(_spelling(spec))` names no linear predictor. " *
                    "Available predictors: " *
                    "$(join(sort(lp_names), ", ")).")
                if !isnothing(labels) && !isempty(labels)
                    cells = get!(pop_overrides, target) do
                        Any[nothing for _ in labels]
                    end
                    for idx in eachindex(labels)
                        _claim!(() -> cells[idx], v -> (cells[idx] = v), spec,
                                "`$target`'s `$(labels[idx])` column")
                    end
                end
                for emitted in unique(values(cat_map))
                    _claim_cat_block!(target, emitted, spec)
                end
                continue
            end

            # A categorical / integer-coded predictor owns its own K-1 contrast
            # block (`cat_<lp>_<c>_beta`) instead of `beta_pop` columns, so it is
            # structurally absent from `popcoefnames`. Resolve it FIRST: nothing
            # in `popcoefnames` can ever collide with a name only
            # `_sb_cat_address_map` knows, and this keeps the block reachable
            # even for an intercept-less `mu ~ 0 + factor(g)` whose `labels` are
            # legitimately empty.
            if haskey(cat_map, spec.coefficient)
                _claim_cat_block!(target, cat_map[spec.coefficient], spec)
                continue
            end

            # One cell mean, by its own `<c>_lvl_<k>` address. A data column or
            # population label of that exact spelling would make the address
            # mean two things, so refuse rather than pick one.
            level_map = info.levels
            if haskey(level_map, spec.coefficient)
                spec.coefficient in something(labels, Symbol[]) && error(
                    "sbimpl: `$(_spelling(spec))` is ambiguous: `$(spec.coefficient)` " *
                    "names both a population coefficient of `$target` and a cell " *
                    "mean of its categorical block. Rename the data column.")
                emitted, level = level_map[spec.coefficient]
                target_cat = get!(cat_overrides, target) do
                    Dict{Symbol,Any}()
                end
                cells = get!(target_cat, emitted) do
                    Any[nothing for _ in 1:info.cells[emitted]]
                end
                element = only(_brm_effect_elements(spec, (spec.coefficient,);
                                                    prefix="sbimpl"))
                _claim!(() -> cells[level], v -> (cells[level] = v), element,
                        "`$target`'s `$emitted` cell mean $level";
                        level_address=true)
                continue
            end

            # A whole interaction term, addressed the way the formula spells
            # it. Claims every `beta_pop` column the term emitted — one for
            # continuous × continuous, K-1 for continuous × categorical. A
            # direct `int_…` label address refines it (level bonus below),
            # mirroring block vs `<c>_lvl_<k>` for cell means.
            if !isnothing(labels) && haskey(interaction_map, spec.coefficient)
                positions = interaction_map[spec.coefficient]
                elements = _brm_effect_elements(spec, labels[positions]; prefix="sbimpl")
                for (idx, element) in zip(positions, elements)
                    lab = labels[idx]
                    cells = get!(pop_overrides, target) do
                        Any[nothing for _ in labels]
                    end
                    _claim!(() -> cells[idx], v -> (cells[idx] = v), element,
                            "`$target`'s `$lab` column")
                end
                continue
            end

            if isnothing(labels)
                error("sbimpl: `$(_spelling(spec))` names no linear " *
                      "predictor with population coefficients. Available predictors: " *
                      "$(join(sort(lp_names), ", ")).")
            end
            idx = findfirst(==(spec.coefficient), labels)
            isnothing(idx) && error(
                "sbimpl: `$(spec.coefficient)` is not a population coefficient of " *
                "`$target`. Available labels: $(join(labels, ", "))." *
                _sb_effect_cat_note(cat_map) * _sb_effect_level_note(level_map) *
                _sb_effect_interaction_note(interaction_map))
            cells = get!(pop_overrides, target) do
                Any[nothing for _ in labels]
            end
            # A direct `int_…` label refines a whole-term `a & b` address on
            # that column alone — the interaction analogue of the cell-mean
            # `<c>_lvl_<k>` bonus.
            in_interaction = any(indices -> idx in indices,
                                 values(interaction_map))
            element = only(_brm_effect_elements(spec, (spec.coefficient,);
                                                prefix="sbimpl"))
            _claim!(() -> cells[idx], v -> (cells[idx] = v), element,
                    "`$target`'s `$(spec.coefficient)` column";
                    level_address=in_interaction)
        end
    end

    # One entry per predictor that any `effect(...)` statement reached. `pop` is
    # `nothing` when only categorical blocks were addressed, so an untouched
    # `beta_pop` keeps the plain `popefs` emission byte for byte. The winning
    # expression is unwrapped here so every downstream consumer keeps seeing a
    # bare expression-or-`nothing`, unaware of the precedence bookkeeping.
    _unwrap(cell) = isnothing(cell) ? nothing : provenance ? cell : cell.expression
    out = Dict{Symbol,Any}()
    for lp in union(keys(pop_overrides), keys(cat_overrides))
        pop = get(pop_overrides, lp, nothing)
        cat = get(cat_overrides, lp, Dict{Symbol,Any}())
        # A cell-mean block's value is its per-level vector; a treatment block's
        # stays the one shared expression.
        _unwrap_cat(v) = v isa AbstractVector ? Any[_unwrap(c) for c in v] : _unwrap(v)
        out[lp] = (; pop = isnothing(pop) ? nothing : Any[_unwrap(c) for c in pop],
                     cat = Dict{Symbol,Any}(k => _unwrap_cat(v) for (k, v) in cat))
    end
    out
end

# Trailing hint for a coefficient that IS in this predictor, just not as a
# `beta_pop` column. `cat_mu_g` (the emitted Stan parameter prefix) is the
# natural wrong guess once a user has read the transpiled code, so name the
# address that does work rather than leaving "Available labels" looking
# exhaustive.
# The per-level addresses of a cell-mean block are positions in the level order
# of the DATA THE MODEL IS BUILT ON, so an address valid at fit time is absent
# from a fresh build on a frame carrying fewer levels. Name what does exist.
function _sb_effect_level_note(level_map)
    isempty(level_map) && return ""
    " Cell-mean level address(es) on this data: " *
    join(("`$a`" for a in sort!(collect(keys(level_map)))), ", ") * "."
end

function _sb_effect_cat_note(cat_map)
    isempty(cat_map) && return ""
    " Categorical contrast block(s) " *
    join(("`$a`" for a in sort!(collect(keys(cat_map)))), ", ") *
    " own their own `cat_<lp>_<c>_beta` parameters rather than `beta_pop` columns; " *
    "address one by that name to set its contrast prior."
end

# Trailing hint naming the whole-term interaction addresses a predictor
# offers. Operands print in key (sorted) order; either surface order addresses
# the same term.
function _sb_effect_interaction_note(interaction_map)
    keys_ = filter(_is_interaction_key, collect(keys(interaction_map)))
    isempty(keys_) && return ""
    spells = sort!(["$(ops[1]) & $(ops[2])"
                    for ops in (_interaction_key_operands(k) for k in keys_)])
    " Interaction term(s) on this data: " *
    join(("`$s`" for s in spells), ", ") *
    " — address one as `effect(<lp>, a & b)` (either operand order) to set " *
    "every `beta_pop` column it emits."
end

# Readers for the `_sb_effect_prior_overrides` value shape. Kept as functions so
# every consumer of the threaded `effect_overrides` dict agrees on it, and so a
# default/empty dict (`Dict{Symbol,Any}()`) reads back as "no override" without
# each call site knowing the entry is a `(; pop, cat)` NamedTuple.
function _sb_pop_effect_overrides(effect_overrides, lp::Symbol)
    e = get(effect_overrides, lp, nothing)
    isnothing(e) ? nothing : e.pop
end
function _sb_cat_effect_overrides(effect_overrides, lp::Symbol)
    e = get(effect_overrides, lp, nothing)
    isnothing(e) ? Dict{Symbol,Any}() : e.cat
end
# `term` is absent from the record when no term-parameter statement exists, so
# the population/categorical assembly stays untouched and every consumer that
# never asks for it keeps its old value shape.
function _sb_term_effect_overrides(effect_overrides, lp::Symbol)
    e = get(effect_overrides, lp, nothing)
    (isnothing(e) || !hasproperty(e, :term)) ? Dict{Symbol,Any}() : e.term
end

function _sb_effect_normal_args(rhs::ExprColumn)
    map(_sb_effect_prior_arg,
        _brm_normal_effect_args(rhs; prefix="sbimpl"))
end

_sb_is_normal_effect_prior(::Nothing) = true
function _sb_is_normal_effect_prior(prior::ExprColumn)
    T = _as_distribution_type(getf(prior))
    !isnothing(T) && T <: Normal && isempty(getkwargs(prior))
end


"""
    _sb_population_prior_rhs(priors; coefficients=false)

Return `(; model, kwargs)` for a population coefficient block. Default and
Normal-only vectors retain the established named submodels; other callable
prior ASTs use a configured generic model while preserving `beta_pop`.
"""
function _sb_population_prior_rhs(priors; coefficients::Bool=false, mod::Module=@__MODULE__, matrix_inputs=nothing)
    default_model = coefficients ? :_popefs_coefs : :popefs
    normal_model = coefficients ? :_popefs_normal_coefs : :_popefs_normal
    (isnothing(priors) || all(isnothing, priors)) &&
        return (; model=default_model, kwargs=NamedTuple())
    if matrix_inputs === nothing && all(_sb_is_normal_effect_prior, priors)
        beta_loc = Any[0.0 for _ in priors]
        beta_scale = Any[1.0 for _ in priors]
        for i in eachindex(priors)
            isnothing(priors[i]) && continue
            beta_loc[i], beta_scale[i] = _sb_effect_normal_args(priors[i])
        end
        return (; model=normal_model,
                kwargs=(; beta_loc=Expr(:vect, beta_loc...),
                         beta_scale=Expr(:vect, beta_scale...)))
    end
    configured = _sb_population_prior_model(priors; coefficients, mod, matrix_inputs)
    (; model=configured.model, kwargs=(; configured.inputs...))
end

_sb_effect_prior_arg(x) = _sb_prior_arg(x)
function _sb_effect_prior_arg(x::ExprColumn)
    logic = _sb_flag_arithmetic(x)
    logic === nothing || return _sb_effect_prior_arg(logic)
    args = map(_sb_effect_prior_arg, getargs(x))
    kwargs = map(_sb_effect_prior_arg, getkwargs(x))
    # Formula parsing captures literal arithmetic as ExprColumns. Evaluate an
    # all-numeric effect-prior hyperparameter in Julia so `log(1 / 8)` retains
    # Julia's floating division semantics instead of becoming Stan integer
    # division. Symbol-bearing expressions stay as Stan expressions.
    if all(a -> a isa Real, args) && all(a -> a isa Real, values(kwargs))
        value = try
            getf(x)(args...; kwargs...)
        catch
            nothing
        end
        value isa Real && return value
    end
    _sb_prior_call(x, args, kwargs, _sb_effect_prior_arg)
end

# The Stan call for a lowered prior argument. A Julia callable Stan spells
# differently (`logistic` -> `inv_logit`, `vcat` -> nested `append_row`, ...)
# takes the spelling likelihood arguments (`_sb_scalar_expr`) and kernel cells
# use, so an omitted response's law, which lowers here, reads its arguments as
# its bound twin does.
function _sb_prior_call(f, args, kwargs)
    if isempty(kwargs)
        stan = _sb_julia_stan_call(f, Any[args...])
        stan === nothing || return stan
    end
    call = Expr(:call, f, args...)
    isempty(kwargs) || insert!(call.args, 2,
        Expr(:parameters, (Expr(:kw, key, value) for (key, value) in pairs(kwargs))...))
    call
end

# The call of `x` on its lowered arguments. A dotted operator keeps its dot, as
# in an observation's arguments (`_sb_scalar_expr`): Stan's `*`, `/` and `^` of
# two matrices are not one value per entry. `lower` is what lowered the arguments.
function _sb_prior_call(x::ExprColumn, args, kwargs, lower=_sb_prior_arg)
    # A plate output is read by cell, as in a likelihood (`sb_plate_outputs.jl`).
    read = _sb_plate_output_read(x, _SB_NO_OUTPUT_READS, lower)
    read === nothing || return read
    f = getf(x)
    f === getindex && return _sb_getindex_expr(x, lower)
    _brm_is_cell_call(f) && return _sb_cell_call(x, _SB_NO_OUTPUT_READS, lower,
        call -> _sb_prior_call(call, args, kwargs))
    _sb_check_dotted_entries(x)
    if _brm_is_julia_library(f) && isnothing(_brm_entrywise_callable(f))
        args = map(getargs(x), args) do arg, value
            cells = _sb_plate_output_cells(arg, _SB_NO_OUTPUT_READS)
            isnothing(cells) ? value :
                Expr(:call, brm_plate_scalars, _sb_read_operands(cells, lower)...)
        end
    end
    call = _sb_prior_call(f, args, kwargs)
    _brm_is_dotted(x) && Meta.isexpr(call, :call, 3) && first(call.args) === f || return call
    f in _SB_COMPARISONS && return _sb_dotted_comparison(f, args...)
    f in (+, -, *, /, ^) ? Expr(:call, Symbol(".", nameof(f)), call.args[2:end]...) : call
end

const _SB_NO_OUTPUT_READS = Dict{Symbol,Any}()

function _sb_prior_call(call::_BRMBroadcastCall, args, kwargs)
    name, operands = _sb_julia_stan_builtin(call.f, args)
    # New data can bring an entry too short for Stan's value to be Julia's.
    fewest = _brm_stan_fewest_entries(call.f)
    fewest > 0 && length(operands) == 1 &&
        (operands = Any[Expr(:call, brm_plate_groups, only(operands), fewest)])
    inputs = Expr(:tuple, operands...)
    isempty(kwargs) || pushfirst!(inputs.args, Expr(:parameters,
        (Expr(:kw, key, value) for (key, value) in pairs(kwargs))...))
    Expr(:., something(name, call.f), inputs)
end

# `maximum.(t)` of a data column calls Stan's function with each entry of `t`. An
# entry too short for it to be Julia's is refused (`_brm_stan_fewest_entries`), and
# so is the length of a number, which Stan does not have. Of a value BRM does not
# know, only Stan has the stored numbers, and they do not say what an entry is.
_sb_check_dotted_entries(@nospecialize(_x)) = nothing
function _sb_check_dotted_entries(x::ExprColumn{<:_BRMBroadcastCall})
    f = getf(x).f
    fewest = _brm_stan_fewest_entries(f)
    _brm_calls_each(x, (sum, length, cumsum, vec, _BRM_STAN_GROUP_CALLS...)) || return nothing
    entries = _brm_data_value(only(getargs(x)))
    call = _brm_julia_name(f)
    entries isa AbstractArray || throw(ArgumentError("SBBRMI: BRM does not know what each entry " *
        "of `v` holds in `$call.(v)`, so it cannot write Stan code for it. Write it in a cell " *
        "with an index, as in `@plate for i in eachindex(x); s[i] = $call(v[i]); end`"))
    reason = (f === length || f in _BRM_STAN_GROUP_CALLS) && any(entry -> entry isa Number, entries) ?
            "an entry is one number" :
        any(entry -> length(entry) < fewest, entries) ? "an entry has fewer than $fewest " *
            (fewest == 1 ? "number" : "numbers") : return nothing
    throw(ArgumentError("SBBRMI: `$call.(v)` calls Stan's function with each entry of `v`, and " *
        "$reason, where Stan's value of `$call` is not Julia's. Of a data column, write it on a " *
        "line of its own, `s = $call.(v)`, which Julia evaluates"))
end

# StanBlocks' data phase (`forward!(::SlicModel)`) types EVERY key in the data
# dict via `stan_type`, so every value handed to the `SlicModel` must be Stan
# data. The shared `_brm_collect_data!` (backend_plan.jl) records the raw of
# every formula-referenced column as reprocess provenance — including raw
# `CategoricalVector`/string predictor columns whose Stan representation is a
# derived integer-code column (`<col>_idx`), NOT the raw column itself. The raw
# is never referenced by the emitted model, so it must be dropped before the
# SlicModel; otherwise `stan_type` errors on it at ALL K (not just K=1). Numeric
# arrays (including ragged vectors-of-vectors), scalars, functions, and tuples
# are all valid data and kept.
_sb_is_stan_data_value(::Any) = true
_sb_is_stan_data_value(v::AbstractArray) =
    eltype(v) <: Real || eltype(v) <: AbstractArray
# The part of the data value `name` that the Stan data hold, or `nothing`. Of a record that
# mixes numbers, arrays and other values, they hold the fields that `statements` read, so
# a field that Stan cannot hold, or with a `missing`, is refused only where it is read.
# A tuple is read by position and is kept whole.
_sb_stan_data_part(v, _name, _statements) = _sb_is_stan_data_value(v) ? v : nothing
function _sb_stan_data_part(v::Union{Tuple,NamedTuple}, name, statements)
    reads = _sb_record_reads(name, statements)
    mixed = eltype(v) >: Missing
    mixed && isempty(reads) && return nothing
    whole = v isa Tuple || name in reads
    _sb_record_part(v, name, whole ? keys(v) : filter(in(reads), keys(v)), mixed && !whole)
end
# The record `v` with what Stan can hold, and with the fields `read` alone if `only_read`.
function _sb_record_part(v, name, read, only_read)
    for field in read
        _sb_holds_missing(v[field]) && _brm_refuse_missing(v isa Tuple ? "$name[$field]" : "$name.$field")
    end
    _sb_stan_field_part(only_read ? v[read] : v)
end
# The fields of the record `name` that statements read, and `name` where they take it whole.
function _sb_record_reads(name, statements)
    reads = Set{Symbol}()
    visit(_x) = nothing
    visit(x::Symbol) = (x === name && push!(reads, name); nothing)
    function visit(x::Expr)
        if x.head === :. && length(x.args) == 2 && x.args[1] === name && x.args[2] isa QuoteNode
            push!(reads, x.args[2].value)
            return nothing
        end
        labelled = x.head === :kw || x.head === :(=) && x.args[1] isa Symbol
        foreach(visit, labelled ? x.args[2:end] : x.args)
    end
    foreach(visit, statements)
    reads
end
_sb_holds_missing(v) = ismissing(v)
_sb_holds_missing(v::Union{Tuple,NamedTuple}) = any(_sb_holds_missing, v)
_sb_holds_missing(v::AbstractArray) = (eltype(v) >: Missing || !(eltype(v) <: Number)) && any(_sb_holds_missing, v)
# What Stan can hold of a field. Julia's other real numbers, such as `π`, are one by value.
_sb_stan_field_part(_) = nothing
_sb_stan_field_part(v::Union{Integer,AbstractFloat}) = v
_sb_stan_field_part(v::Real) = float(v)
_sb_stan_field_part(v::AbstractArray) = _sb_holds_numbers(v) ? v : nothing
function _sb_stan_field_part(v::NamedTuple)
    parts = map(_sb_stan_field_part, v)
    kept = filter(field -> parts[field] !== nothing, keys(v))
    isempty(kept) ? nothing : NamedTuple{kept}(parts)
end
function _sb_stan_field_part(v::Tuple)
    parts = map(_sb_stan_field_part, v)
    any(isnothing, parts) ? nothing : parts
end
_sb_holds_numbers(v) = v isa Union{Integer,AbstractFloat}
_sb_holds_numbers(v::AbstractArray) = _sb_is_stan_data_value(v) &&
    (eltype(v) <: Union{Integer,AbstractFloat} || all(_sb_holds_numbers, v))
# The new value of a record or a tuple that the fitted Stan data hold as `fitted`.
_sb_replayed_record(_name, new, _fitted) = new
_sb_replayed_record(name, new::Tuple, _fitted) =
    _sb_record_part(_brm_data_vec(name, new), name, keys(new), false)
function _sb_replayed_record(name, new::NamedTuple, fitted)
    fitted isa NamedTuple || return new
    fields = keys(fitted)
    absent = setdiff(fields, keys(new))
    isempty(absent) || error("sbimpl: reprocess: the record `$name` of the new data lacks ",
        join(("`$field`" for field in absent), ", "), ", which the model reads.")
    _sb_record_part(map(_brm_data_field, new[fields]), name, fields, false)
end

# BRM stores values of its own as data, as the length of `z[1:n]` or an argument of a law,
# under a name made from the model's. Where the model gives that name a value, Stan would
# read the data in its place.
function _sb_check_stored_names(operations, data, preproc, statements)
    given = Set{Symbol}()
    for statement in statements
        target = Meta.isexpr(statement, :(=), 2) ? first(statement.args) :
            Meta.isexpr(statement, :call, 3) && first(statement.args) === :~ ? statement.args[2] : nothing
        name = _sb_bound_name(target)
        isnothing(name) || push!(given, name)
    end
    for (key, operation) in pairs(operations)
        haskey(preproc, key) && preproc[key].kind in (:prior_constant, :declared_extent, :family_by_code) ||
            haskey(data, key) && key in given && !_sb_scores_data(operation) || continue
        if _sb_gives_stored(operation, get(preproc, key, nothing), data[key])
            # The data have the value already.
            filter!(x -> !(Meta.isexpr(x, :(=), 2) && first(x.args) === key), statements)
            continue
        end
        error("SBBRMI: the model stores a value as data under the name `$key`, as a length or a " *
            "number that another statement needs, and it also gives that name a value of its own. " *
            "The two can differ, if only in a replay on other data. Rename `$key`.")
    end
end
# Whether the name has the stored value itself: `z_n = n` beside `z[1:n] .~ ...`, or a
# number that no rows or records of the data give, `b_n = 3` beside `b ~ MvNormal(v, 1)`. The
# stored value is the fit's, and a replay computes `maximum(g)` and `settings.n` from its own.
_sb_gives_stored(@nospecialize(_x), _entry, _stored) = false
function _sb_gives_stored(x::NamedColumn, entry, stored)
    parent(x) isa ExprColumn{typeof(assign)} || return false
    value = last(getargs(parent(x)))
    number = _brm_data_value(value)
    number isa Real && stored isa Real && isequal(number, stored) && !_sb_reads_rows(value) &&
        return true
    extent = isnothing(entry) ? nothing : entry.raw_ref
    !isnothing(entry) && entry.kind === :declared_extent && (_sb_same_raw_ref(value, extent) ||
        value isa NamedColumn && extent isa NamedColumn && name(value) === name(extent))
end
# Whether `x` reads more of the data than single numbers, which are all that a replay
# keeps, or what it reads is not known.
_sb_reads_rows(@nospecialize(x)) = _sb_reads_rows(x, _BRMVisitedDeclarations())
_sb_reads_rows(@nospecialize(x), _seen) = x isa AbstractColumn
_sb_reads_rows(x::Union{Tuple,NamedTuple}, seen) = any(v -> _sb_reads_rows(v, seen), values(x))
_sb_reads_rows(x::AbstractArray, seen) =
    !(x isa AbstractArray{<:Number}) && any(v -> _sb_reads_rows(v, seen), x)
_sb_reads_rows(x::ExprColumn, seen) =
    _sb_reads_rows(getargs(x), seen) || _sb_reads_rows(values(getkwargs(x)), seen)
_sb_reads_rows(x::DataColumn, _seen) = !(parent(x) isa Number)
_sb_reads_rows(x::NamedColumn, seen) =
    _brm_first_visit!(seen, x) && _sb_reads_rows(parent(x), seen)
# On a refit the stored value is computed from the new data, and so has to be the name's.
function _sb_check_refit_names(sb, new_data, df)
    for (key, operation) in _brm_operation_entries(sb.parent)
        haskey(new_data, key) && operation isa NamedColumn &&
            parent(operation) isa ExprColumn{typeof(assign)} || continue
        entry = get(sb.preproc, key, nothing)
        isnothing(entry) || entry.kind in (:prior_constant, :declared_extent, :family_by_code) || continue
        value = last(getargs(parent(operation)))
        _brm_data_value(value) isa Real && new_data[key] isa Real || continue
        scalars = filter!(field -> !_brm_df_has_column(df, first(field)),
            _sb_hook_scalar_columns!(Dict{Symbol,Any}(), value))
        number = value isa Real ? value :
            _brm_data_value(_brm_rebind_value(value, _BRMReplayData(df, scalars)))
        isnothing(number) || isequal(number, new_data[key]) || error("sbimpl: reprocess: the model " *
            "gives `$key` the value $number on the new data, and BRM stores $(new_data[key]) under " *
            "that name for another statement. Rename `$key` and build the model again.")
    end
end
# Whether the name is a column of the data that the model gives a law.
_sb_scores_data(@nospecialize(x)) = x isa NamedColumn && parent(x) isa ExprColumn{typeof(~)} &&
    (lhs = first(getargs(parent(x))); !(lhs isa NamedColumn && parent(lhs) isa MissingColumn))

# Stan reserved keywords. BRM names each emitted Stan `data` variable verbatim
# after its DataFrame column (`keys(data)` below), so a column named `lower`,
# `upper`, `real`, `int`, ... would be emitted as `vector[lower_n] lower;` — a
# program `transpiles()` accepts but `stanc` rejects with "Ill-formed
# identifier ... reserved keyword". The set is exactly the identifiers this
# `stanc` rejects, enumerated against the pinned compiler (snag
# `reserved-keyword`). It is deliberately NOT broadened to the full C++ keyword
# list: `stanc` accepts `double`/`float`/`class`/... as identifiers, so
# rejecting those here would break currently-compiling models.
const _SB_STAN_RESERVED_IDENTIFIERS = Set{Symbol}((
    :functions, :data, :parameters, :model, :transformed, :generated, :quantities,
    :return, :if, :else, :while, :for, :in, :break, :continue, :profile, :print,
    :reject, :target, :int, :real, :complex, :vector, :row_vector, :matrix, :array,
    :tuple, :void, :ordered, :positive_ordered, :simplex, :unit_vector,
    :sum_to_zero_vector, :cholesky_factor_corr, :cholesky_factor_cov, :corr_matrix,
    :cov_matrix, :complex_vector, :complex_row_vector, :complex_matrix, :lower,
    :upper, :offset, :multiplier, :var, :typedef, :struct, :auto, :export, :extern,
    :static,
    # `:true`/`:false` are the Bool literals in Julia, not Symbols — quote them.
    Symbol("true"), Symbol("false"),
))


# Post-emission observation triage: run the plan collector over the emitted
# body (read-only; no deepcopies) and count bound vs unconditioned
# observations. Fitted (bound, nothing unbound) proceeds silently; a program
# with unconditioned observations warns once, naming them; a program with no
# observation at all errors loudly, redirecting to the one supported prior
# spelling (keep the statement, omit the response column). Running on the
# EMITTED body — rather than the formula — is what makes kernel-cell
# observations (`pk_obs`/`qt_obs` inside `kernel(...)`) and fused statements
# resolve with the same role logic the plan itself uses; synthesized latents
# (`total`, `tau`, LKJ factors) never match and stay priors.
Base.@nospecializeinfer function _sb_observation_triage(@nospecialize(sb::SBBRMI))
    declarations = _sb_plan_declarations(sb.model.model, sb.data, sb.parent, sb.model.mod)
    missing_sources = Set{Symbol}()
    fresh_sources = _sb_existing_covariates(sb.preproc)
    for e in values(sb.preproc)
        e.kind === :missing_response && push!(missing_sources, e.raw_ref)
        e.kind === :joint_missing_response && push!(missing_sources, e.const_.completion_key)
    end
    bound = count(d -> d.role === :observation &&
                  (!isnothing(d.data_source) || d.target in missing_sources),
                  declarations)
    # A scan's seed and steps observe one response through several statements.
    unbound = sort!(unique!(Symbol[d.target for d in declarations
                           if d.role === :observation && isnothing(d.data_source) &&
                              !(d.target in missing_sources) && !(d.target in fresh_sources)]))
    function include_call(prefix, fitted)
        nested = _sb_observation_triage(fitted)
        append!(unbound, (Symbol(prefix, :., target) for target in nested.unbound))
        union!(fresh_sources, (Symbol(prefix, :., target) for target in nested.fresh_sources))
        nested.bound
    end
    for entry in values(sb.preproc)
        if entry.kind === :brm_component
            bound += include_call(entry.const_.target, entry.const_.fitted)
        elseif entry.kind === :collection_cells
            for (index, fitted) in pairs(entry.const_.fits)
                bound += include_call(Symbol(entry.raw_ref, :., index), fitted)
            end
        end
    end
    (; bound, unbound, fresh_sources)
end

# The targets of the emitted priors that hold a `restricted(...)` law
# (`_sb_restricted_prior!`), including a margin of a vector prior.
_sb_restricted_targets!(out, _) = out
function _sb_restricted_targets!(out, x::Expr)
    if x.head === :call && length(x.args) == 3 && x.args[1] === :~ &&
       _sb_holds_restricted(x.args[3])
        name = x.args[2] isa Symbol ? x.args[2] : _sb_plan_lhs_name(x.args[2])
        isnothing(name) || push!(out, name)
        return out
    end
    foreach(a -> _sb_restricted_targets!(out, a), x.args)
    out
end
_sb_holds_restricted(_) = false

# A restriction can forward-simulate even when its scale is sampled. Let
# StanBlocks decide placement, and only trace if the warning needs it.
function _sb_prior_draw_message(sb::SBBRMI)
    restricted = unique!(_sb_restricted_targets!(Symbol[], sb.model.model))
    if !isempty(restricted)
        kinds = _traced_output_kinds(sb)
        filter!(name -> get(kinds, name, nothing) === :parameter, restricted)
    end
    if isempty(restricted)
        return "no likelihood reaches the model block, so parameters and " *
               "responses forward-simulate in generated quantities."
    end
    names = join(map(s -> "`$s`", restricted), ", ")
    "this program needs a sampler for $names. StanBlocks keeps a `restricted` " *
    "prior and its dependencies in the parameters block when the probability " *
    "inside its bounds varies with a sampled argument or bound."
end

Base.@nospecializeinfer function _sb_triage_emitted(@nospecialize(sb::SBBRMI),
                                                    triage=_sb_observation_triage(sb))
    (; bound, unbound, fresh_sources) = triage
    if !isempty(unbound)
        names = join(map(s -> "`$s`", unbound), ", ")
        if bound >= 1
            @warn("sbimpl: $names bind(s) no data column — fitting on $bound " *
                  "bound observation(s); the unbound statement(s) lower " *
                  "unconditionally (forward-simulated unless likelihood-reaching). " *
                  "If one was meant to be fitted, its data column is missing " *
                  "or misnamed.")
        else
            @warn("sbimpl: $names bind(s) no data column — building the " *
                  "unconditioned (prior) program: " * _sb_prior_draw_message(sb) *
                  " If you meant to fit, the response column is missing or misnamed.")
        end
        return nothing
    end
    (bound >= 1 || !isempty(fresh_sources)) && return nothing
    error("sbimpl: this `@brm` declares no observation — no `response ~ " *
          "distribution(...)` statement binds data, and none is present " *
          "without data either. Every `@brm` needs an observation statement; " *
          "for prior draws keep the statement and omit the response column " *
          "from the data — dropping the statement is not supported.")
end

# Declare observation stems to SLIC from the same emitted-body roles as the
# plan. Bound observations use their source column, including kernel aliases:
# group CV can eliminate their data inputs, while predictive carriers still
# need that source identity. Whole-LHS unbound observations use their target.
# An omitted kernel cell observation uses the plate's hygienic stem, because
# StanBlocks renames fresh cell bindings before tracing their `~`.
Base.@nospecializeinfer function _sb_declared_observations(body, data, @nospecialize(brmi),
                                                          mod::Module)
    declarations = _sb_plan_declarations(body, data, brmi, mod)
    unbound_cell = _sb_unbound_cell_observations(brmi)
    names = Symbol[]
    for d in declarations
        d.role === :observation || continue
        if !isnothing(d.data_source)
            push!(names, d.data_source)
        elseif isempty(d.context)
            push!(names, d.target)
        elseif (d.context, d.target) in unbound_cell
            length(d.context) == 1 || error(
                "sbimpl: expected a top-level kernel plate for omitted cell observation")
            push!(names, Symbol(only(d.context), :_, d.target))
        end
    end
    Tuple(sort!(unique!(names)))
end

# Plate-nested omitted outcomes, read from the FORMULA: `(context, cell target)`
# pairs whose in-cell `~` is an unconditioned observation. The plan collector
# cannot infer this from the emitted body — an unconditioned in-cell `~` is
# syntactically identical to a per-cell prior (`_sb_plan_value_ref(::Symbol)`
# is true, so the obs-shaped gate cannot separate them) — so the emitter's own
# classification (`_sb_kernel_unbound_cell_idx`) is re-derived here from the
# same body. Kernel doblocks emit at top level, hence the single-element
# context.
function _sb_unbound_cell_observations(brmi)
    found = Set{Tuple{Tuple{Vararg{Symbol}},Symbol}}()
    for (target, op_nc) in pairs(brmi.operations)
        op = _as_expr_column(parent(op_nc)); isnothing(op) && continue
        getf(op) === (~) || continue
        opargs = getargs(op)
        length(opargs) == 2 || continue
        rhs = _as_expr_column(opargs[2]); isnothing(rhs) && continue
        getf(rhs) === kernel || continue
        dcols = getargs(rhs)
        isempty(dcols) && continue
        parts = _sb_kernel_lambda_parts(first(dcols))
        isnothing(parts) && continue
        params, body_stmts = parts
        for i in _sb_kernel_unbound_cell_idx(dcols[2:end], params, body_stmts)
            push!(found, ((target,), params[i]))
        end
    end
    found
end

_as_data_column(x::DataColumn) = x
_as_data_column(_) = nothing

_as_symbol(s::Symbol) = s
_as_symbol(_) = nothing

_as_int_vec(v::AbstractVector{<:Integer}) = v
_as_int_vec(_) = nothing

_as_real_vec(v::AbstractVector{<:Real}) = v
_as_real_vec(_) = nothing

_as_integer(x::Integer) = x
_as_integer(_) = nothing

_as_error_exception(e::ErrorException) = e
_as_error_exception(_) = nothing

# `stan_code`, `stan_model` and `stan_instantiate` are StanBlocks' own
# functions: BRM adds methods for its types and re-exports the same bindings,
# so `using StanBlocks` beside `using BayesianRegressionModels` leaves them
# unambiguous. A `SlicModel` (also one rebuilt from an emitted `SBBRMI`, such
# as a `cv_groups` model marked with `StanBlocks.stan.maybecv`) takes
# StanBlocks' own method, which traces in the newest method world.

# Display configured submodels from their actual emitted statements. Keep the
# compiler's value-callee path intact: a merge expression inside a SLIC call
# does not have the same tracing/binding contract. The display instead binds
# each configuration once, then uses its name in the body.
_sb_display_tree(x) = x
_sb_display_tree(x::QuoteNode) = QuoteNode(_sb_display_tree(x.value))
_sb_display_tree(x::Expr) = Expr(x.head,
    (_sb_display_tree(a) for a in x.args if !(a isa LineNumberNode))...)


_sb_display_symbols!(out, x) = out
_sb_display_symbols!(out, x::Symbol) = push!(out, x)
_sb_display_symbols!(out, x::QuoteNode) = _sb_display_symbols!(out, x.value)

function _sb_display_symbols!(out, x::Expr)
    foreach(a -> _sb_display_symbols!(out, a), x.args)
    out
end


Base.show(io::IO, sb::SBBRMI) = begin
    print(io, "SBBRMI with data keys = ", sort(collect(keys(sb.data))), "\n")
    (; submodels, definitions, body) = _sb_display_parts(sb)
    if !isempty(submodels)
        println(io, "BRM submodels:")
        foreach(submodel -> println(io, submodel), submodels)
    end
    if !isempty(definitions)
        println(io, "configured submodels:")
        foreach(definition -> println(io, definition), definitions)
    end
    print(io, "emitted @slic body:\n")
    print(io, body)
end


# ---- declaration-driven generative plans -----------------------------------

"""
    GenerativeDeclaration

One emitted sampling declaration in a [`GenerativePlan`](@ref).

- `role` is `:prior` or `:observation`. A `:prior` includes structured latent
  submodels such as `popefs`, `ranef_correlated`, and `plate`, not only scalar
  distribution calls.
- `target` and `family` are the emitted SLIC binding and RHS head.
- `data_source` is the original data key for an observation (including a
  plate-local alias such as `kernel_y => dv`), otherwise `nothing`.
- `draw` is the canonical binding a generative executor should use for an
  observation, otherwise `nothing`. For top-level observations this matches
  StanBlocks' current posterior-predictive `*_gen` name. Nested plate
  observations are inventoried too, but consumers must discover their actual
  executable twins through `stan_descriptor`: the emitted names are based on
  `data_source`, not this plate-local target. A ragged base has a flat draw and
  a group-aggregate likelihood, both carrying the observed group boundaries.
- `context` names enclosing plate results, outermost first.
- `expression` is an exact snapshot of the emitted `~` expression.

The remaining fields decompose that RHS call so an executor never has to parse
the snapshot itself:

- `arguments` are the RHS call's positional arguments, in order (the rate of
  `exponential(1)`, the eta of `lkj_corr_cholesky(1.)`).
- `keywords` is a `NamedTuple` of every RHS keyword argument, verbatim.
- `annotation` is the LHS type annotation (`:(vector[3])` for
  `kernel_z::vector[3] ~ ...`), or `nothing` for a bare LHS.
- `dimension` normalises the *two* ways a declaration can spell its size into
  one tuple: the `m`/`n`/`o` (or `size`) keyword that StanBlocks' `autotype`
  reads, and the LHS `::T[s...]` annotation, which wins when both are present.
  `()` means the declaration spells no size of its own — it is a scalar, or its
  extent comes from the data or from a submodel's internals (`popefs`,
  `ranef_correlated`) rather than from this declaration.
- `constraints` is the subset of `keywords` StanBlocks folds into the declared
  type: `lower`, `upper`, `offset`, `multiplier`. **This is the field that makes
  a half-normal visible**: `std_normal(; n=3, lower=0.)` and `std_normal(; n=3)`
  differ only here.

Entries of `arguments`, `dimension`, and `constraints` are the emitted
expressions, not evaluated values: an entry may be a literal, or a `Symbol` that
is a key of the plan's `data`, or a larger `Expr`. Resolve symbolic sizes
against `plan.data`.

`constraints` reports only the constraints spelled **on this declaration**.
Families carry their own implied support (`exponential` is positive,
`beta` lives on `[0, 1]`) — that is a property of `family`, held in StanBlocks'
`autokwargs` table or a `ValueFamily`'s intrinsic support, and BRM deliberately
does not duplicate it here.

The declaration is intentionally backend-level: it describes what BRM really
emitted after formula terms introduced their latent blocks, rather than a
second model-specific interpretation of the `@brm` source.
"""
struct GenerativeDeclaration
    role::Symbol
    target::Symbol
    family::Any
    data_source::Union{Nothing,Symbol}
    draw::Union{Nothing,Symbol}
    context::Tuple{Vararg{Symbol}}
    expression::Expr
    arguments::Tuple
    keywords::NamedTuple
    annotation::Union{Nothing,Symbol,Expr}
    dimension::Tuple
    constraints::NamedTuple
end

"""
    GenerativePlan

An introspectable, replayable snapshot of an `SBBRMI`'s actual emitted
declarations. `model`, `data`, and `preproc` are copied together at plan
construction, while `declarations` inventories every emitted sampling site,
including priors introduced inside `kernel(...)` plates and every observation
in a multi-output model.

Construct with [`generative_plan`](@ref). [`stan_code`](@ref), `stan_data`,
`stan_model` and `stan_instantiate` accept a plan and read its `model`, and
[`reprocess`](@ref) preserves the existing SBBRMI replay contract (including
its correct-or-loud unsupported cases).
Plans constructed from a reusable `@brm` builder also retain that builder so
`generative_plan(plan, new_df)` can rebuild the same declarations for genuinely
new groups.

This is a declaration plan, not an RNG executor: it does not claim that a
component-wise consumer draw is prior-predictive. Its purpose is to expose the
one authoritative program and provenance an executor must consume.
"""
struct GenerativePlan{P,M,D,PP,DS,B,CV,HO,EB}
    parent::P
    model::M
    data::D
    preproc::PP
    declarations::DS
    builder::B
    cv_groups::CV
    held_out::HO
    bindings::EB
end

# Keep the pre-held-out positional shape source-compatible. New plans derived
# through the public constructors always carry the explicit selection field.
GenerativePlan(parent, model, data, preproc, declarations, builder, cv_groups) =
    GenerativePlan(parent, model, data, preproc, declarations, builder,
                   cv_groups, Set{Symbol}())
GenerativePlan(parent, model, data, preproc, declarations, builder, cv_groups, held_out) =
    GenerativePlan(parent, model, data, preproc, declarations, builder, cv_groups,
                   held_out, Dict{Symbol,NamedTuple}())

_sb_plan_lhs_name(x::Symbol) = x
_sb_plan_lhs_name(x::Expr) =
    (x.head === :(::) || x.head === :ref) && !isempty(x.args) ?
        _sb_plan_lhs_name(x.args[1]) : nothing
_sb_plan_lhs_name(_) = nothing

# A prior `restricted(family, args...; lower, upper)` (`_sb_restricted_prior!`)
# is planned as its family's call with the bounds as keywords, as before it
# was wrapped: the family, its arguments and its declaration constraints.
_sb_plan_unrestricted(x) = x

# The call head as the generative plan names a family. The Stan extension reads
# a head it resolved for a caller's module (a `GlobalRef` to one of its
# submodels or functions, `_sb_qualify_own`) back as the name BRM's tables are
# keyed by.
_sb_plan_head(head) = head
_sb_plan_family(x::Expr) = begin
    x = _sb_plan_unrestricted(x)
    if x.head === :call && !isempty(x.args)
        _sb_plan_head(x.args[1])
    elseif x.head === :do && !isempty(x.args)
        _sb_plan_family(x.args[1])
    else
        x.head
    end
end
_sb_plan_family(x) = x

_sb_plan_generated(context, target) =
    Symbol(join((context..., target), "_"), "_gen")

# A configured term prior is spliced into the emitted body as a `SlicModel`
# value.  Its `mod` field is the stable namespace where the submodel was
# defined, not mutable model state, and Julia deliberately refuses to
# `deepcopy` a `Module`.  Copy the model payload while retaining that namespace
# by identity. Value families likewise own immutable definitions and retain
# their namespace/callable identities; copy the surrounding syntax, not the
# family. Ordinary emitted leaves keep the historical `deepcopy` path.
_sb_plan_copy(x) = deepcopy(x)
_sb_plan_copy(x::Module) = x

_sb_plan_copy(x::QuoteNode) = QuoteNode(_sb_plan_copy(x.value))
_sb_plan_copy(x::Expr) = Expr(x.head, map(_sb_plan_copy, x.args)...)

# The LHS type annotation, if any: `z::vector[3] ~ rhs` -> `:(vector[3])`.
_sb_plan_annotation(x::Expr) =
    x.head === :(::) && length(x.args) == 2 ? _sb_plan_copy(x.args[2]) : nothing
_sb_plan_annotation(_) = nothing

# Split the emitted RHS call into positional args and keyword args. `do`-block
# RHSs (`plate(...) do ...`) split on the underlying call, matching `family`.
_sb_plan_as_kw(x::Expr) = x.head === :kw && length(x.args) == 2 ?
    (x.args[1]::Symbol => _sb_plan_copy(x.args[2])) : nothing
_sb_plan_as_kw(_) = nothing

_sb_plan_call_parts(x) = ((), NamedTuple())
function _sb_plan_call_parts(x::Expr)
    x = _sb_plan_unrestricted(x)
    x.head === :do && !isempty(x.args) && return _sb_plan_call_parts(x.args[1])
    x.head === :call && !isempty(x.args) || return ((), NamedTuple())
    args, kws = Any[], Pair{Symbol,Any}[]
    for a in x.args[2:end]
        if a isa Expr && a.head === :parameters
            for p in a.args
                kw = _sb_plan_as_kw(p)
                isnothing(kw) || push!(kws, kw)
            end
            continue
        end
        kw = _sb_plan_as_kw(a)
        isnothing(kw) ? push!(args, _sb_plan_copy(a)) : push!(kws, kw)
    end
    (Tuple(args), (; kws...))
end

# StanBlocks' `autotype` reads sizes from `m`/`n`/`o` in that order, else `size`
# (functions.jl `autotype`), and folds these four keywords into the declared
# type's constraints (forward.jl typed-LHS path).
_sb_plan_size_kwargs() = (:m, :n, :o)
_sb_plan_constraint_kwargs() = (:lower, :upper, :offset, :multiplier)

# One tuple for both spellings of a declared size. The LHS `::T[s...]`
# annotation is the declared type's own size, so it wins over the keyword form.
function _sb_plan_dimension(annotation, kwargs)
    if annotation isa Expr && annotation.head === :ref && length(annotation.args) >= 2
        return Tuple(_sb_plan_copy.(annotation.args[2:end]))
    end
    sizes = Any[kwargs[k] for k in _sb_plan_size_kwargs() if haskey(kwargs, k)]
    isempty(sizes) || return Tuple(sizes)
    haskey(kwargs, :size) || return ()
    s = kwargs[:size]
    s isa Expr && s.head === :tuple ? Tuple(_sb_plan_copy.(s.args)) : (_sb_plan_copy(s),)
end

_sb_plan_constraints(kwargs) = (;
    (k => kwargs[k] for k in _sb_plan_constraint_kwargs() if haskey(kwargs, k))...)

_sb_plan_param_names(x::Symbol) = (x,)
_sb_plan_param_names(x::Expr) = if x.head === :tuple
    Tuple(filter(!isnothing, map(_sb_plan_lhs_name, x.args)))
else
    name = _sb_plan_lhs_name(x)
    isnothing(name) ? () : (name,)
end
_sb_plan_param_names(_) = ()

_sb_plan_plate_parts(x) = nothing
function _sb_plan_plate_parts(x::Expr)
    x.head === :do || return nothing
    length(x.args) == 2 || return nothing
    call, lambda = x.args
    call isa Expr && call.head === :call && !isempty(call.args) &&
        call.args[1] === :plate || return nothing
    lambda isa Expr && lambda.head === :-> && length(lambda.args) == 2 ||
        return nothing
    iterables = filter(a -> !(a isa Expr && a.head === :parameters), call.args[2:end])
    params = _sb_plan_param_names(lambda.args[1])
    (; iterables=Tuple(iterables), params, body=lambda.args[2])
end

# Emitted-RHS value references: the bare Symbols in argument positions, as
# opposed to bare literals. Call heads and keyword names are skipped — only
# argument positions count. The family a `truncated` prior passes as its call's
# first argument is no value either (`_sb_truncated_family_index`).
_sb_plan_value_refs!(out, x::Symbol) = push!(out, x)
_sb_plan_value_refs!(out, ::QuoteNode) = out
function _sb_plan_value_refs!(out, x::Expr)
    first_value = x.head === :call || x.head === :kw ? 2 : 1
    family = _sb_truncated_family_index(x)
    for i in first_value:length(x.args)
        i === family || _sb_plan_value_refs!(out, x.args[i])
    end
    out
end
_sb_plan_value_refs!(out, x::AbstractVector) =
    (foreach(a -> _sb_plan_value_refs!(out, a), x); out)
_sb_plan_value_refs!(out, _) = out
_sb_plan_value_refs(x) = _sb_plan_value_refs!(Set{Symbol}(), x)
# STRICT check: does this distribution call reference a value at all?
_sb_plan_obs_shaped(rhs) = false
_sb_plan_obs_shaped(rhs::Expr) =
    rhs.head === :call && length(rhs.args) >= 2 &&
    !isempty(_sb_plan_value_refs(rhs))

# Formula keys whose unbound top-level `~` may classify as an observation.
# Two shapes are parameter priors rather than omitted responses:
# - the RHS reads only literals and scalar data constants. A named numeric
#   constant rides in data exactly where a literal would sit (brm-use "named
#   numeric constants ride in data"), so `a ~ normal(a0, s0)` classifies like
#   `a ~ normal(0.1, 0.5)`. It reads no parameter, so even a bound column
#   under it would inform nothing. A `dirichlet(...)` concentration BRM places
#   in data (`s ~ dirichlet(s_alpha)`, the R2D2 shares) is such a constant too.
# - the RHS reads no row-varying value and another statement reads the
#   target: a latent such as `a ~ normal(0, tau)` feeding `mu = exp(a) .* x`.
#   A leaf nothing reads (`y ~ normal(mu0, sigma)`) stays an observation —
#   that is the omitted-response spelling — and so does a statement reading
#   non-scalar data or anything computed from it (`m ~ normal(m_mu, s)`).
# A predictor term emitted as a SLIC submodel call is never an observation,
# whatever it reads (`_sb_plan_submodel_term`).
function _sb_plan_observation_keys(body, data, @nospecialize(brmi), mod::Module)
    statements = _sb_plan_statements(body)
    constants = Set{Symbol}(k for (k, v) in pairs(data) if v isa Real)
    for stmt in statements
        rhs = _sb_plan_statement_rhs(stmt)
        Meta.isexpr(rhs, :call) && first(rhs.args) === :dirichlet || continue
        union!(constants, (k for k in _sb_plan_value_refs(rhs) if haskey(data, k)))
    end
    varying = setdiff(Set{Symbol}(keys(data)), constants)
    read = Set{Symbol}()
    for stmt in statements
        rhs = _sb_plan_statement_rhs(stmt)
        isnothing(rhs) || _sb_plan_value_refs!(read, rhs)
    end
    observable = Set{Symbol}(keys(brmi.operations))
    # Emission order is definition order, so one forward pass propagates
    # row variation through assignments and sampled statements.
    for stmt in statements
        rhs = _sb_plan_statement_rhs(stmt)
        isnothing(rhs) && continue
        bounded = stmt.head === :call &&
            _sb_plan_declares_bounds(brmi, _sb_plan_lhs_name(stmt.args[2]))
        refs = bounded ? _sb_plan_bounded_refs(rhs, varying) : _sb_plan_value_refs(rhs)
        if stmt.head === :call
            target = _sb_plan_lhs_name(stmt.args[2])
            _sb_plan_submodel_term(brmi, target, rhs, mod) && delete!(observable, target)
            # A declared vector parameter is a prior whatever data sizes it.
            if _sb_plan_vector_prior(brmi, target)
                delete!(observable, target)
                continue
            end
        end
        if any(in(varying), refs)
            union!(varying, _sb_plan_param_names(stmt.args[end - 1]))
        elseif stmt.head === :call && (bounded || !isempty(refs))
            target = _sb_plan_lhs_name(stmt.args[2])
            # Scalar data constants can parameterize an observation-only law
            # too. Its omission remains an observation, even without row data
            # or fitted parameters to distinguish it from a parameter prior.
            _sb_plan_observation_only(brmi, target) && continue
            (issubset(refs, constants) || target in read) &&
                delete!(observable, target)
        end
    end
    observable
end

# `x ~ D(args...; lower, upper)` (`_brm_declares_bounds`) bounds the one draw
# `x`, and the emitted law keeps those keywords (`_sb_restricted_prior!`).
function _sb_plan_declares_bounds(@nospecialize(brmi), target)
    target isa Symbol && _brm_has_operation(brmi, target) || return false
    op = _named_op(_brm_operation(brmi, target))
    op isa ExprColumn{typeof(~)} || return false
    rhs = last(getargs(op, 2))
    rhs isa ExprColumn && _brm_declares_bounds(rhs)
end
# Such a law's value references, as RKBRMI reads them (`_rk_bound_references!`):
# a row-varying bound gives the one draw no rows, and the draw's own check refuses
# it by the parameter's name (`_sb_check_scalar_bounds`). The other names a bound
# reads, and every argument's, count as for any law. A bounded law with nothing
# else to read is a prior, as a literal law is.
function _sb_plan_bounded_refs(rhs, varying)
    refs = Set{Symbol}()
    law = _sb_plan_unrestricted(rhs)
    Meta.isexpr(law, :call) || return _sb_plan_value_refs!(refs, law)
    family = _sb_truncated_family_index(law)
    for (i, arg) in enumerate(law.args), kw in (Meta.isexpr(arg, :parameters) ? arg.args : (arg,))
        (i == 1 || i === family) && continue
        if Meta.isexpr(kw, :kw) && kw.args[1] in (:lower, :upper)
            union!(refs, setdiff!(_sb_plan_value_refs(kw.args[2]), varying))
        else
            _sb_plan_value_refs!(refs, kw)
        end
    end
    refs
end

function _sb_plan_observation_only(@nospecialize(brmi), target)
    target isa Symbol && _brm_has_operation(brmi, target) || return false
    op = _named_op(_brm_operation(brmi, target))
    op isa ExprColumn{typeof(~)} || return false
    lhs, rhs = getargs(op, 2)
    lhs isa NamedColumn && parent(lhs) isa MissingColumn && rhs isa ExprColumn ||
        return false
    _sb_observation_only_law(getf(rhs), rhs)
end
# A non-data name declared with a vector law, `x[1:n] .~ Family.(...)` or
# `x ~ MvNormal(...)`, is a parameter: its data (the length, the mean, an
# elementwise scale) size it, and no response with that name exists to omit.
function _sb_plan_vector_prior(@nospecialize(brmi), target)
    target isa Symbol && _brm_has_operation(brmi, target) || return false
    op = _named_op(_brm_operation(brmi, target))
    op isa ExprColumn{typeof(~)} || return false
    lhs, rhs = getargs(op, 2)
    lhs isa NamedColumn && parent(lhs) isa MissingColumn && rhs isa ExprColumn || return false
    f = getf(rhs)
    # A covariance or correlation factor also has a fixed shape, whatever
    # supplies its scale, dimension or shape. It cannot be an omitted row response.
    f === _brm_vector_prior || f isa _BRMMatrixMarker ||
        f === LKJCovarianceFactor || (f isa Type && f <: Union{MvNormal,LKJCholesky})
end

_sb_plan_statements(x::Expr) = x.head === :block ? x.args : (x,)
_sb_plan_statements(x) = (x,)
# The RHS of a top-level `lhs ~ rhs` or `lhs = rhs`; `nothing` otherwise.
_sb_plan_statement_rhs(x::Expr) =
    x.head === :call && length(x.args) == 3 && x.args[1] === :~ ? x.args[3] :
    x.head === :(=) && length(x.args) == 2 ? x.args[2] : nothing
_sb_plan_statement_rhs(_) = nothing

# The declaration inventory of an emitted top-level body, shared by the
# construction triage, the SLIC observation declaration and `generative_plan`.
# `mod` is the namespace the emitted body resolves its callees in.
function _sb_plan_declarations(body, data, @nospecialize(brmi), mod::Module)
    declarations = GenerativeDeclaration[]
    data_scope = Dict{Symbol,Union{Nothing,Symbol}}(k => k for k in keys(data))
    _sb_plan_collect!(declarations, body, data_scope, (),
                      _sb_plan_observation_keys(body, data, brmi, mod),
                      Set{Symbol}(), _sb_unbound_cell_observations(brmi))
    _sb_plan_family_by_declarations(declarations, body)
end

# A declared vector's `family_by` prior (`_sb_emit_family_by_vector!`) is one
# slice statement per law, `p[p_rows_k] ~ law_k(…)`, each over the rows the
# code gives that law (`brm_family_by_rows`). It is one declaration of `p`,
# as a `@scan`'s array is: family `:family_by`, the code its argument, its
# slice statements its expression, and its size the vector's declaration.
function _sb_plan_family_by_declarations(declarations, body)
    rows = Dict{Symbol,Any}()
    annotations = Dict{Symbol,Any}()
    for statement in _sb_plan_statements(body)
        if Meta.isexpr(statement, :(=), 2) && first(statement.args) isa Symbol &&
                Meta.isexpr(last(statement.args), :call) &&
                first(last(statement.args).args) in (brm_family_by_rows, brm_family_by_all_rows)
            rows[first(statement.args)] = last(statement.args)
        elseif Meta.isexpr(statement, :(::), 2) && first(statement.args) isa Symbol
            annotations[first(statement.args)] = last(statement.args)
        end
    end
    isempty(rows) && return declarations
    selected(d) = d.role === :prior && Meta.isexpr(d.expression, :call, 3) &&
        Meta.isexpr(d.expression.args[2], :ref, 2) &&
        get(rows, d.expression.args[2].args[2], nothing) !== nothing
    merged = GenerativeDeclaration[]
    for d in declarations
        selected(d) || (push!(merged, d); continue)
        index = findfirst(m -> m.family === :family_by && m.target === d.target &&
            m.context == d.context, merged)
        if index === nothing
            annotation = _sb_plan_copy(get(annotations, d.target, nothing))
            code = _sb_plan_copy(rows[d.expression.args[2].args[2]].args[2])
            push!(merged, GenerativeDeclaration(:prior, d.target, :family_by, nothing,
                nothing, d.context, Expr(:block, d.expression), (code,), (;), annotation,
                _sb_plan_dimension(annotation, (;)), (;)))
        else
            push!(merged[index].expression.args, d.expression)
        end
    end
    merged
end

function _sb_plan_collect!(declarations, x, data_scope, context, obs_keys, plate_params,
                           unbound_cell)
    x isa Expr || return nothing
    if x.head === :block
        foreach(stmt -> _sb_plan_collect!(declarations, stmt, data_scope, context,
                                          obs_keys, plate_params, unbound_cell), x.args)
        return nothing
    end
    # A cell's `local` binding is the statement it wraps; its plate removed the
    # shadowed outer name from the cell's data scope.
    x.head === :local && length(x.args) == 1 &&
        return _sb_plan_collect!(declarations, only(x.args), data_scope, context,
                                 obs_keys, plate_params, unbound_cell)
    # A cell's `@scan` writes each array it carries through its seeds and its
    # steps (`h[1] ~ …`, `h[t] ~ …`), and StanBlocks declares that array once:
    # one declaration per array, family `:scan` (a structural site, like
    # `:plate`), with the whole recurrence as its expression.
    if _is_brm_scan(x)
        sites = GenerativeDeclaration[]
        _sb_plan_collect!(sites, x.args[end], data_scope, context, obs_keys,
                          plate_params, unbound_cell)
        for target in unique(site.target for site in sites)
            site = first(s for s in sites if s.target === target)
            push!(declarations, GenerativeDeclaration(site.role, target, :scan,
                site.data_source, site.draw, site.context, _sb_plan_copy(x),
                (), (;), site.annotation, (), (;)))
        end
        return nothing
    end
    # The step loop's statements are the scan's.
    if x.head === :for
        return _sb_plan_collect!(declarations, x.args[end], data_scope, context,
                                 obs_keys, plate_params, unbound_cell)
    end
    # A cell's `AR1Normal` calls BRM's AR(1) submodel
    # (`_sb_cell_ar1_normal_calls`) on the response passed as `obs`, or on its
    # own drawn series, `<node>_obs`, when the response is omitted: one
    # observation of that response, family `:AR1Normal`, the submodel call as
    # its expression.
    if _sb_plan_ar1_normal_call(x)
        arguments, keywords = _sb_plan_call_parts(x.args[3])
        observed = haskey(keywords, :obs)
        target = observed ? keywords.obs : _sb_plan_lhs_name(x.args[2])
        draw = observed ? _sb_plan_generated(context, target) :
            Symbol(join((context..., target), "_"), "_obs")
        push!(declarations, GenerativeDeclaration(:observation, target, :AR1Normal,
            get(data_scope, target, nothing), draw, Tuple(context), _sb_plan_copy(x),
            arguments, keywords, nothing, (), (;)))
        return nothing
    end
    if x.head === :call && length(x.args) >= 3 && x.args[1] === :~
        target = _sb_plan_lhs_name(x.args[2])
        isnothing(target) && error(
            "generative_plan: cannot identify emitted sampling LHS `$(x.args[2])`")
        rhs = x.args[3]
        data_source = get(data_scope, target, nothing)
        # Bound data is an observation. So is an UNBOUND formula statement
        # (top-level, named by the `@brm` program) or plate parameter whose
        # emitted RHS references a value: that is an unconditioned
        # observation — the response omitted from the data — not a prior.
        # Synthesized latents (`total`, `tau`, LKJ factors) have no formula
        # key and never match; literal priors (`sigma ~ exponential(1)`)
        # fail the value check, and `obs_keys` already excludes priors over
        # named data constants (`_sb_plan_observation_keys`). All stay `:prior`.
        role = if !isnothing(data_source)
            :observation
        elseif !isempty(context) && target in plate_params && _sb_plan_obs_shaped(rhs)
            :observation
        elseif !isempty(context) && (context, target) in unbound_cell
            # Omitted kernel outcome: the emitter dropped this cell parameter
            # from the plate (count form) and its in-cell `~` forward-simulates.
            # No obs-shaped gate here — the formula-level
            # classification (a `MissingColumn` positional observed in-cell) is
            # already as discriminating as `data_source`: per-cell priors and
            # synthesized latents never match it, while even a literal-RHS
            # unbound outcome stays an observation like its bound sibling.
            :observation
        elseif isempty(context) && target in obs_keys && _sb_plan_obs_shaped(rhs)
            :observation
        else
            :prior
        end
        draw = role === :observation ? _sb_plan_generated(context, target) : nothing
        annotation = _sb_plan_annotation(x.args[2])
        arguments, keywords = _sb_plan_call_parts(rhs)
        push!(declarations, GenerativeDeclaration(
            role, target, _sb_plan_family(rhs), data_source, draw,
            Tuple(context), _sb_plan_copy(x), arguments, keywords, annotation,
            _sb_plan_dimension(annotation, keywords),
            _sb_plan_constraints(keywords)))

        plate = _sb_plan_plate_parts(rhs)
        if !isnothing(plate)
            nested_scope = copy(data_scope)
            nested_params = copy(plate_params)
            for (param, iterable) in zip(plate.params, plate.iterables)
                param isa Symbol || continue
                push!(nested_params, param)
                iterable isa Symbol || continue
                source = get(data_scope, iterable, nothing)
                isnothing(source) || (nested_scope[param] = source)
            end
            # A `local` cell binding is the cell's own value, never the outer
            # data of that name: it is a prior, not an observation of the data.
            for stmt in _sb_plan_statements(plate.body)
                local_name = _sb_local_name(stmt)
                isnothing(local_name) || delete!(nested_scope, local_name)
            end
            _sb_plan_collect!(declarations, plate.body, nested_scope, (context..., target),
                              obs_keys, nested_params, unbound_cell)
        end
        return nothing
    end
    nothing
end


# Resolve public response names through the emitted declaration inventory. This
# is what makes a nested `qy ~ normal(...)` inside `kernel(..., qt_y, ...)`
# addressable as `held_out=:qt_y`: the declaration records `target=:qy` and
# `data_source=:qt_y`, while StanBlocks must receive the mark on the latter.
#
# `cover_all` re-applies a set the artifact already recorded, which may cover
# every observation: `population_model` holds them all out.
Base.@nospecializeinfer function _sb_apply_held_out(@nospecialize(sb::SBBRMI), held_out;
                                                    cover_all::Bool=false, prefix="sbimpl")
    request = _brm_held_out_request(held_out; prefix)
    isempty(request.names) && return sb
    inventory = _sb_held_out_inventory(sb)
    selected = _brm_resolve_held_out(request, inventory.aliases, inventory.sources,
                                     inventory.unbound; prefix, cover_all)
    _sb_mark_held_out(sb, selected)
end

# Every observation's response data source, under each name that addresses it.
Base.@nospecializeinfer function _sb_held_out_inventory(@nospecialize(sb::SBBRMI))
    plan = _generative_plan(sb, nothing, Set{Symbol}())
    aliases = Dict{Symbol,Set{Symbol}}()
    sources = Set{Symbol}()
    unbound = Symbol[]
    for declaration in plan.declarations
        declaration.role === :observation || continue
        source = declaration.data_source
        # Unbound observations (response omitted) are not holdable: there is
        # no data to mark. They are skipped here, not errored — the coverage
        # check below turns holding out everything else into the redirect.
        if isnothing(source)
            push!(unbound, declaration.target)
            continue
        end
        haskey(sb.data, source) || error(
            "sbimpl: observation `$(declaration.target)` resolves to absent Stan " *
            "data key `$source`; cannot apply `held_out`")
        push!(sources, source)
        for alias in (declaration.target, source)
            push!(get!(() -> Set{Symbol}(), aliases, alias), source)
        end
    end
    (; aliases, sources, unbound)
end


"""
    generative_plan(sb::SBBRMI) -> GenerativePlan
    generative_plan(builder::Function, df; mod=@__MODULE__, cv_groups=Set(), centered_groups=Set(), held_out=()) -> GenerativePlan
    generative_plan(plan::GenerativePlan, new_df; cv_groups=plan.cv_groups, centered_groups=nothing, held_out=<plan's hold-outs>) -> GenerativePlan

Snapshot the declarations BRM actually emitted. The inventory is derived from
`sb.model.model`, so auto-introduced population coefficients, random-effect
blocks, named linear predictors consumed by `kernel(...)`, observation
families, and multiple outputs
cannot drift from the fitted model.

Use the reusable-builder form when future schedules may contain new groups:

```julia
builder = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    y .~ Normal.(mu, sigma)
end
plan = generative_plan(builder, schedule; mod=@__MODULE__)
new_population_plan = generative_plan(plan, new_schedule)
```

The plan form evaluates the fit's draws on `new_df`, so it keeps the fitted
preprocessing, as [`reprocess`](@ref) does: the mean and SD of `zscale(x)`, the
levels of a factor, the interval of an `hsgp(x)` basis, and the times of an
`ar(time)` or `dar(time)` path. Only the levels of the grouping factors come
from `new_df`. A factor level the fit did not see is refused. For a new fit on
`new_df`, with preprocessing of its own, call `generative_plan(builder, new_df)`.

The `SBBRMI` form has no reusable formula builder to apply to genuinely new
groups; use [`reprocess`](@ref) on that plan for the existing frozen-constant
replay semantics instead.

`centered_groups` selects the centered parameterization per grouping factor,
exactly as in [`SBBRMI`](@ref). The builder form defaults to empty; the plan
form defaults to `nothing`, which infers the source plan's own centered groups
— read off its emitted declarations, so a centered fit rebuilds centered
unless explicitly overridden. A group named in both `cv_groups` and
`centered_groups` is refused by the `SBBRMI` constructor, as at fit time.

`held_out` takes the [`SBBRMI`](@ref) form. The plan form defaults to the
source plan's hold-outs; a value replaces them, and `held_out=()` holds nothing
out.
"""
generative_plan(sb::SBBRMI) = _generative_plan(sb, nothing, Set{Symbol}())

# The plan form's default: the source plan's own centered groups, read off its
# EMITTED declarations rather than trusted from any stored kwarg — the emission
# is the record, so a rebuild cannot disagree with the fit it replays. Only
# plain `Symbol` groups qualify; typed `mm(...)` blocks (a tuple group) never
# have a centered sibling.
_generative_plan_centered(plan::GenerativePlan) =
    Set{Symbol}(b.group for b in ranef_blocks(plan)
                if !b.noncentered && b.group isa Symbol)

function generative_plan(builder::Function, df;
                         mod::Module=@__MODULE__, cv_groups=Set{Symbol}(),
                         centered_groups=Set{Symbol}(),
                         total_groups=(), s2z_groups=(), s2z_rho=nothing,
                         s2z_coordinates=:contrasts, held_out=(),
                         _frozen_preproc=nothing, _replay::Bool=false)
    brmi = Base.invokelatest(builder, df)
    brmi isa BRMI || error(
        "generative_plan: builder returned $(typeof(brmi)); expected a BRMI from `@brm begin ... end`")
    cv_groups = cv_groups isa Set ? cv_groups : Set{Symbol}(cv_groups)
    centered_groups = centered_groups isa Set ? centered_groups : Set{Symbol}(centered_groups)
    _generative_plan(SBBRMI(brmi; mod, cv_groups, centered_groups, total_groups,
                            s2z_groups, s2z_rho, s2z_coordinates, held_out,
                            _frozen_preproc, _replay),
                      builder, cv_groups)
end

function generative_plan(plan::GenerativePlan, new_df;
                         cv_groups=plan.cv_groups, held_out=plan.held_out,
                         centered_groups=nothing)
    isnothing(plan.builder) && error(
        "generative_plan: this plan was built from an SBBRMI and has no reusable `@brm` builder. " *
        "Construct it with `generative_plan(builder, df)` to rebuild the same declarations for new groups.")
    isempty(s2z_effect_blocks(plan)) || throw(ArgumentError(
        "generative_plan: S2Z blocks cannot be rebuilt for new groups yet; " *
        "recovery-aware draw transport is not implemented"))
    # `nothing` infers the source plan's own centered groups off its emitted
    # declarations (after the builder check, so a builder-less plan still
    # reports the missing builder rather than a declaration walk).
    centered_groups = isnothing(centered_groups) ? _generative_plan_centered(plan) :
        (centered_groups isa Set ? centered_groups : Set{Symbol}(centered_groups))
    # Preserve the fitted representation and population/random basis relation:
    # exactly the fitted blocks, so a fit that mixed exact totals with
    # conventional blocks of one group rebuilds mixed. An empty selection also
    # preserves an explicit conventional opt-out.
    selected = [b.group => b.predictor for b in total_effect_blocks(plan)]
    # A rebuild evaluates the fit's draws on the new rows (`_replay`), so it
    # keeps the fitted preprocessing: a coefficient means what it meant in the
    # fit only on the fitted scaling, levels and basis. Grouping levels alone
    # come from the new rows, and `transport_draws` matches those by label. The
    # exact-total blocks read their fitted grouping records themselves.
    fitted = isempty(selected) ? filter(((_, entry),) ->
        !(entry.kind in (:group_index, :multi_membership)), plan.preproc) : plan.preproc
    # The builder and the fitted terms below read one copy of the new columns.
    new_df = _brm_owned_data(new_df)
    brmi = Base.invokelatest(plan.builder,new_df)
    sb = _brm_with_stan_replay() do
        SBBRMI(brmi;mod=plan.model.mod,cv_groups,centered_groups,held_out,total_groups=selected,
               _frozen_preproc=isempty(fitted) ? nothing : fitted, _replay=true)
    end
    _generative_plan(_sb_keep_fitted_terms(sb,fitted,new_df),plan.builder,cv_groups)
end


Base.show(io::IO, plan::GenerativePlan) = begin
    nprior = count(d -> d.role === :prior, plan.declarations)
    nobs = count(d -> d.role === :observation, plan.declarations)
    print(io, "GenerativePlan with $nprior prior/latent and $nobs observation declarations")
end


# ---- reprocess / restan_data (decision nr3v8n A) ----------------------------

function _sb_resample_group_set(groups)
    groups === nothing && return Set{Symbol}()
    values = groups isa Symbol ? (groups,) : groups
    values isa AbstractString && error(
        "sbimpl: `resample_groups` expects a Symbol or collection of Symbols, " *
        "got $(repr(values))")
    collected = try
        collect(values)
    catch
        error("sbimpl: `resample_groups` expects a Symbol or collection of " *
              "Symbols, got $(repr(values))")
    end
    all(v -> v isa Symbol, collected) || error(
        "sbimpl: `resample_groups` expects only Symbols, got $(repr(collected))")
    Set{Symbol}(collected)
end

# A parentblock margin groups its member rows through a generated column.
# Select all projections of an authored field, as well as the model-scope
# column if the fit also uses one under that name. Preserve unknown selectors
# so the ordinary replay validation can report them.
function _sb_member_resample_groups(groups, sources, preproc)
    selected = setdiff(groups, values(sources))
    for (column, source) in sources
        source in groups && push!(selected, column)
    end
    for e in values(preproc)
        e.kind === :group_index && e.raw_ref in groups && push!(selected, e.raw_ref)
    end
    union!(selected, intersect(groups, _sb_cdar_by_columns(preproc)))
end

# `seen` holds the pairs of declarations compared so far, as a declaration is
# read from several places.
_sb_same_raw_ref(a, b) = _sb_same_raw_ref(a, b, Set{Any}())
_sb_same_raw_ref(a, b, _seen) = isequal(a, b)
_sb_same_raw_ref(::DataColumn, ::DataColumn, _seen) = true
_sb_same_raw_ref(a::JointResponseColumn, b::JointResponseColumn, seen) =
    a.impute == b.impute &&
    _sb_same_raw_ref(joint_response_columns(a), joint_response_columns(b), seen)
function _sb_same_raw_ref(a::NamedColumn, b::NamedColumn, seen)
    name(a) === name(b) || return false
    pair = (_brm_declaration_key(a), _brm_declaration_key(b))
    pair in seen && return true
    push!(seen, pair)
    _sb_same_raw_ref(parent(a), parent(b), seen)
end
_sb_same_raw_ref(a::ExprColumn, b::ExprColumn, seen) =
    getf(a) === getf(b) && _sb_same_raw_ref(getargs(a), getargs(b), seen) &&
    _sb_same_raw_ref(getkwargs(a), getkwargs(b), seen)
_sb_same_raw_ref(a::_BRMIndexedSource, b::_BRMIndexedSource, seen) =
    _sb_same_raw_ref(a.value, b.value, seen) && _sb_same_raw_ref(a.index, b.index, seen)
_sb_same_raw_ref(a::Tuple, b::Tuple, seen) =
    length(a) == length(b) && all(ab -> _sb_same_raw_ref(ab..., seen), zip(a, b))
_sb_same_raw_ref(a::AbstractArray, b::AbstractArray, seen) =
    axes(a) == axes(b) && all(ab -> _sb_same_raw_ref(ab..., seen), zip(a, b))
_sb_same_raw_ref(a::NamedTuple, b::NamedTuple, seen) =
    keys(a) == keys(b) && all(
        ab -> _sb_same_raw_ref(ab..., seen), zip(values(a), values(b)))

# The replay's preprocessing records: the fit's, except that each resampled
# group's levels are those of `new_df` (its new levels are drawn, not looked
# up). `template` is the re-emission with the groups cv-contagious; a record
# it has that `training` lacks (or the reverse) means the re-emission is not
# the fitted model's shape.
function _sb_resample_preproc(training, template, groups, new_df)
    # A consumer term's record is the template's own call, which the replay
    # re-invokes on the new frame; an artifact built before those records
    # existed has none.
    training_keys = Set(k for (k, e) in training if e.kind !== :submodel_hook)
    template_keys = Set(k for (k, e) in template if e.kind !== :submodel_hook)
    training_keys == template_keys || error(
        "sbimpl: resample replay: the re-emission changed the preprocessed model " *
        "shape (training-only keys: " *
        "$(sort!(collect(setdiff(training_keys, template_keys)))); new-only keys: " *
        "$(sort!(collect(setdiff(template_keys, training_keys))))). Preserve fitted " *
        "factor/design dimensions, rebuild an SBBRMI built by an older " *
        "BayesianRegressionModels, or build and fit a genuinely new model.")
    out = Dict{Symbol,PreprocEntry}()
    for key in training_keys
        old = training[key]
        new = template[key]
        (old.kind === new.kind && _sb_same_raw_ref(old.raw_ref, new.raw_ref)) || error(
            "sbimpl: resample replay: preprocessing record `$key` changed from " *
            "$(old.kind)/$(repr(old.raw_ref)) to " *
            "$(new.kind)/$(repr(new.raw_ref)); the re-emission is not the " *
            "fitted model.")
        out[key] = _sb_resampled_record(old, groups, new_df, new)
    end
    for (key, e) in template
        e.kind === :submodel_hook && (out[key] = e)
    end
    out
end

# A replay record of a fitted one: a resampled group's `:group_index` record is
# over the levels `new_df` names, and a `cdar` term whose `by` column is resampled
# redraws the levels its rows name (`_sb_cdar_redraw!`); every other record is the fit's.
# A column of a joined `|ID|` block is over the labels the block's resampled
# columns name together: the re-emission `template` records which those are when
# it redraws some of them, otherwise every column is resampled.
function _sb_resampled_record(e::PreprocEntry, groups, new_df, template::PreprocEntry=e)
    if e.kind === :group_index && e.raw_ref in groups && haskey(template.const_, :columns)
        # Older fits could lose this metadata to another use of the index.
        # Re-emitting the fit recovers the columns and their block.
        redraw = get(template.const_, :redraw,
                     (; columns=template.const_.columns))
        return PreprocEntry(:group_index, merge(template.const_,
            (; levels=_sb_joint_redraw_levels(redraw, template.const_.id, new_df))),
            e.raw_ref, true)
    end
    e.kind === :group_index && e.raw_ref in groups &&
        return _sb_resampled_group_index(e, new_df)
    e.kind === :cdar && e.raw_ref[2] in groups && return PreprocEntry(
        :cdar, merge(e.const_, (; resample=true)), e.raw_ref, e.dim_coupled)
    e
end

# The replay record of a repeated component whose members group their own
# effects by a port `resample_groups` selected (`_sb_member_group_selection`):
# each member is its re-emitted (cv-sized) fit with the fit's preprocessing,
# its selected groupings over the levels the member's replay rows name. Its
# frozen replay (`_sb_replay_collection_cells!`) then codes those rows into the
# new levels, whose effects the parent's mark draws in generated quantities.
function _sb_resampled_member_cells(training::PreprocEntry, template::PreprocEntry, ports, df)
    old, new = training.const_, template.const_
    length(old.fits) == length(new.fits) || error(
        "sbimpl: resample replay: the re-emission changed the number of members of ",
        "`$(template.raw_ref)` from $(length(old.fits)) to $(length(new.fits)).")
    fits = map(eachindex(new.fits)) do i
        fit = new.fits[i]
        selected = Set{Symbol}(p for p in ports if _sb_member_groups_by(fit, p))
        inputs = (; (formal => _brm_df_column(df, outer)[i] for (formal, outer) in new.inputs)...)
        preproc = _sb_resample_preproc(old.fits[i].preproc, fit.preproc, selected, inputs)
        SBBRMI(fit.parent, fit.model, fit.data, preproc, copy(fit.held_out),
               fit.bindings, fit.source)
    end
    PreprocEntry(:collection_cells, _BRMCollectionCellReplay(fits, new.inputs, new.prepared),
                 template.raw_ref, template.dim_coupled)
end

# Every member grouping a resample re-emission sized by its replay levels
# carries a size local `… = maximum(<index>)` (`_sb_emit_group_blocks!`), through
# which the parent's mark on the stacked index re-draws its weights. A member
# can be traced only through the parent's call, so its body is read directly.
function _sb_assert_member_cv(fit, ports, key)
    body = fit.model.model.args
    for (idx, e) in fit.preproc
        e.kind === :group_index && e.raw_ref in ports || continue
        any(s -> Meta.isexpr(s, :(=), 2) && s.args[2] == :(maximum($idx)), body) || error(
            "sbimpl: `resample_groups` reaches the member grouping `$(e.raw_ref)` of ",
            "`$key`, but its block has no level count sized by the replay rows. ",
            "Stratified, multi-membership, consumer structured-term, and derived-scale ",
            "R2D2 blocks are not supported by this new-population emission.")
    end
end

# The parent's own groupings (not a member's) that a selector names.
_sb_parent_groups_by(preproc, g::Symbol) =
    any(e -> e.kind === :group_index && e.raw_ref === g, values(preproc)) ||
    g in _sb_cdar_by_columns(preproc)

# The `by` columns of a model's `cdar` terms, which `resample_groups` may name.
_sb_cdar_by_columns(preproc) =
    Set{Symbol}(e.raw_ref[2] for e in values(preproc) if e.kind === :cdar)

# A resampled group's `:group_index` record over the levels `df` names; the
# replay codes its rows into them, and its effects are drawn for each.
function _sb_resampled_group_index(e::PreprocEntry, df)
    raw = _brm_df_column(df, e.raw_ref)
    raw isa AbstractVector || error(
        "sbimpl: reprocess: random-effects grouping column `$(e.raw_ref)` " *
        "must be a vector, got $(typeof(raw))")
    PreprocEntry(:group_index, (; levels=_brm_fit_levels(raw),
                 n_groups_key=e.const_.n_groups_key), e.raw_ref, true)
end

function _sb_assert_cv_reemission(sb::SBBRMI, groups)
    plan = generative_plan(sb)
    cdar_by = _sb_cdar_by_columns(sb.preproc)
    for group in groups
        hits = GenerativeDeclaration[]
        for d in plan.declarations
            d.role === :prior || continue
            haskey(d.keywords, :group_idx) || continue
            idx = d.keywords.group_idx
            idx isa Symbol || continue
            entry = get(plan.preproc, idx, nothing)
            entry isa PreprocEntry || continue
            entry.kind === :group_index || continue
            _sb_index_redraws(entry, group, groups) || continue
            haskey(entry.const_, :by) && error(
                "sbimpl: `resample_groups=[:$group]` reaches the stratified " *
                "`gr($group, by=$(entry.const_.by))` random-effect block " *
                "`$(d.target)`. Stratified, multi-membership, consumer " *
                "structured-term, and derived-scale R2D2 blocks are not " *
                "supported by this new-population emission.")
            push!(hits, d)
        end
        isempty(hits) && !(group in cdar_by) && error(
            "sbimpl: `resample_groups` names `$group`, but the model has no " *
            "ordinary random-effect block with a tracked group index on that " *
            "column, and no `cdar(...; by=$group)` term.")
        for d in hits
            expected = Symbol(d.target, :_n_g)
            get(d.keywords, :n_groups, nothing) === expected && continue
            _sb_cv_sized_group_block(sb.model.model, get(d.keywords, :beta, nothing),
                                     d.keywords.group_idx) && continue
            error(
                "sbimpl: `resample_groups=[:$group]` reaches random-effect " *
                "block `$(d.target)`, but that block has no cv-contagious size " *
                "local `$expected`. Stratified, multi-membership, consumer " *
                "structured-term, and derived-scale R2D2 blocks are not " *
                "supported by this new-population emission.")
        end
    end
    nothing
end

# Whether the block a statement indexes by `entry`'s column redraws `group`'s
# levels: its own column, or, for a joined `|ID|` block indexed by a resampled
# column, any column the block redraws with it.
function _sb_index_redraws(entry::PreprocEntry, group, groups)
    entry.raw_ref === group && return true
    haskey(entry.const_, :columns) && entry.raw_ref in groups || return false
    group in (haskey(entry.const_, :redraw) ? entry.const_.redraw.columns :
              entry.const_.columns)
end

# A grouped HSGP's per-level weights `beta` are a prepass-2.5 group block; for
# a group in `cv_groups` its size is the local `<beta>_n_g = maximum(<g>_idx)`
# (`_sb_emit_group_blocks!`), which carries the index's `maybecv` mark.
function _sb_cv_sized_group_block(body::Expr, block, idx)
    block isa Symbol || return false
    size = Symbol(block, :_n_g)
    any(s -> Meta.isexpr(s, :(=)) && s.args[1] === size && s.args[2] == :(maximum($idx)),
        body.args)
end

include("condition_groups.jl")


# The replay rows each masked-only HSGP axis carries (decision 1fk9b29); its
# other rows may hold `missing`, which passes through as 0.0.
function _sb_reprocess_masked_axes(sb::SBBRMI, df)
    out = Dict{Symbol,BitVector}()
    for (axis, (_, masks)) in _brm_masked_axis_refs(sb.parent)
        _brm_df_has_column(df, axis) || continue
        out[axis] = _brm_masked_axis_union(length(_brm_df_column(df, axis)),
            [(name(m), _brm_df_column(df, name(m))) for m in masks])
    end
    out
end

# The stratum data of a stratified `gr(g, by=b)` index whose replay rows `idx`
# codes. Frozen, every level keeps its fitted stratum (a replay row placing its
# level in another stratum is refused); fresh, the strata are `df`'s. Writes
# the stratum keys and returns the record's stratum fields.
function _sb_reprocess_strata!(new_data, handled, e::PreprocEntry, idx, df, freeze::Bool)
    (; by, stratum_idx_key, n_strata_key) = e.const_
    by_raw = _brm_df_column(df, by)
    by_raw isa AbstractVector || error(
        "sbimpl: reprocess: stratum column `$by` of `gr($(e.raw_ref), by=$by)` " *
        "must be a vector, got $(typeof(by_raw))")
    strata = freeze ? e.const_.strata : _brm_fit_levels(by_raw)
    by_idx = _sb_apply_group_levels(strata, by_raw, by)
    stratum_idx = if freeze
        fitted = e.const_.stratum_idx
        for (row, (level, stratum)) in enumerate(zip(idx, by_idx))
            fitted[level] == stratum || error(
                "sbimpl: reprocess: `gr($(e.raw_ref), by=$by)`: row $row puts level ",
                "`$(e.const_.levels[level])` in stratum `$(strata[stratum])`, but the ",
                "fit has it in stratum `$(strata[fitted[level]])`. A level's stratum is ",
                "part of the fitted model; rebuild to fit a different stratification.")
        end
        fitted
    else
        _sb_stratum_idx(idx, by_idx, e.raw_ref, by)
    end
    new_data[stratum_idx_key] = stratum_idx
    new_data[n_strata_key] = length(strata)
    push!(handled, stratum_idx_key, n_strata_key)
    (; by, strata, stratum_idx, stratum_idx_key, n_strata_key)
end

# A grouped HSGP's projection and hyper-predictor columns use replayed codes.
_sb_reads_level_codes(e::PreprocEntry) =
    e.kind === :hsgp_level_value ||
    (e.kind === :hsgp && e.const_ isa NamedTuple && haskey(e.const_, :level_index))

function _sb_reprocess_column_length(df, column, what)
    col = _brm_df_column(df, column)
    col isa AbstractVector || error(
        "sbimpl: reprocess: $what `$column` must be a vector, got $(typeof(col))")
    length(col)
end

# The step grid of a walk replay (`_sb_rw1`, `_sb_cdar`) and how many steps it
# appends past the fitted one. A prediction replay (`freeze_constants=true`)
# keeps the fitted grid and appends the later steps, a forecast; a fresh-fit
# replay samples every step, so the new rows' steps join the grid as
# parameters, wherever they fall.
_sb_walk_replay_grid(fitted, raw, term, freeze::Bool) = freeze ?
    _brm_walk_replay_steps(fitted, raw, term; prefix="sbimpl: reprocess") :
    (_brm_cdar_levels(vcat(fitted, collect(raw))), 0)


# A `cdar` replay that redraws no level binds the fit's own empty new-level data.
# A term built before redrawn levels existed has no such keys and needs none, and
# independent levels have no factors (`_sb_cdar_iid`).
function _sb_cdar_redraw_none!(new_data, handled, keys, n_groups::Int)
    haskey(keys, :n_new_groups) || return
    new_data[keys.n_new_groups] = 0
    push!(handled, keys.n_new_groups)
    haskey(keys, :A_new) || return
    new_data[keys.A_new] = zeros(0, n_groups)
    new_data[keys.L_new] = zeros(0, 0)
    push!(handled, keys.A_new, keys.L_new)
    nothing
end


function _sb_cdar_redraw_factors(e::PreprocEntry, df, fitted, redrawn)
    group_col = e.raw_ref[2]
    isempty(redrawn) && return zeros(0, length(fitted)), zeros(0, 0)
    Cfit = e.const_.L * e.const_.L'
    unseen = setdiff(redrawn, fitted)
    levels, C = if isempty(unseen)
        fitted, Cfit
    else
        key = get(e.const_, :cor_key, nothing)
        isnothing(key) && error(
            "sbimpl: reprocess: `resample_groups=[:$group_col]` draws `cdar` levels the ",
            "fit did not see ($(join(unseen, ", "))), whose correlation to the fitted ",
            "levels needs `cor` over all of them, but the term's `cor=` is not a data ",
            "field the replay can supply. Write `cor=` as a data field.")
        _brm_df_has_column(df, key) || error(
            "sbimpl: reprocess: `resample_groups=[:$group_col]` draws `cdar` levels the ",
            "fit did not see ($(join(unseen, ", "))); their correlation to the fitted ",
            "levels needs the replay data to carry `$key` over the sorted union of the ",
            "fitted and the replay's `$group_col` levels.")
        all_levels = _brm_cdar_levels(vcat(fitted, redrawn))
        Cu = _brm_cdar_cor_matrix(_brm_df_column(df, key))
        size(Cu) == (length(all_levels), length(all_levels)) || error(
            "sbimpl: reprocess: `$key` is $(size(Cu)), but a replay that draws `cdar` ",
            "levels the fit did not see reads it over the sorted union of the fitted and ",
            "the replay's `$group_col` levels, $(length(all_levels)) of them.")
        _brm_cdar_factor(Cu)
        at = [findfirst(==(g), all_levels) for g in fitted]
        maximum(abs.(Cu[at, at] .- Cfit); init=0.0) <= 1e-8 || error(
            "sbimpl: reprocess: `$key` over the fitted `$group_col` levels differs from ",
            "the fitted `cor`; its rows and columns follow the sorted union of the ",
            "fitted and the replay's levels, and its fitted block must be the fit's.")
        all_levels, Cu
    end
    r = [findfirst(==(g), levels) for g in redrawn]
    kept = findall(g -> !(g in redrawn), fitted)
    kk = [findfirst(==(fitted[j]), levels) for j in kept]
    A = zeros(length(redrawn), length(fitted))
    S = C[r, r]
    if !isempty(kept)
        B = C[r, kk] / LinearAlgebra.cholesky(LinearAlgebra.Symmetric(C[kk, kk]))
        A[:, kept] = B
        S = S - B * C[kk, r]
    end
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(S); check=false)
    LinearAlgebra.issuccess(F) || error(
        "sbimpl: reprocess: the redrawn `$group_col` levels' correlation given the ",
        "fitted levels the replay keeps is not positive definite: a redrawn level is ",
        "determined by the kept ones under `cor`.")
    A, Matrix{Float64}(F.L)
end

# Replay and the StanBlocks rebinding guard must agree on every matrix a
# single preprocessing record owns. The names on the left are fields of
# _BRMPreprocessResult.values, those on the right are emitted data keys.
function _sb_preproc_outputs(key, e::PreprocEntry)
    c = e.const_
    e.kind === :spline && return (; primary=key, penalty=c.zpen_key)
    e.kind === :tensor_spline && return (;
        primary=key, rr=c.zrr_key, rn=c.zrn_key, nr=c.znr_key)
    if e.kind === :hsgp
        # A data-selected periodic kernel stores harmonics as omega2.
        return haskey(c, :omega2_key) ?
            (; primary=key, omega2=c.omega2_key, rho_lower=c.rho_lower_key) :
            (; primary=key, harmonics=c.harmonics_key, rho_lower=c.rho_lower_key)
    end
    (; primary=key)
end

# Recompute one transform-output data key against `df`. `freeze=true` applies
# the stored training constant (prediction-replay); `freeze=false` re-derives
# the constant from `df`, then applies (fresh-fit semantics). Writes the
# regenerated key(s) into `new_data`, the (possibly re-derived) record into
# `new_preproc`, and marks every key it owns in `handled`.
function _sb_reprocess_entry!(new_data, new_preproc, handled, key::Symbol, e::PreprocEntry, df, freeze::Bool)
    replay_and_bind = function(input; prefix="sbimpl: reprocess")
        replay = _brm_replay_preprocess(e, input; freeze, prefix)
        for (value_name, data_key) in pairs(_sb_preproc_outputs(key, e))
            new_data[data_key] = getproperty(replay.values, value_name)
            data_key === key || push!(handled, data_key)
        end
        new_preproc[key] = replay.entry
        replay
    end
    if e.kind === :static
        new_data[key] = deepcopy(e.const_)
        new_preproc[key] = e
    elseif e.kind === :constant
        value = _sb_replayed_constant(key, e, df, freeze)
        new_data[key] = copy(value)
        new_preproc[key] = freeze ? e : PreprocEntry(:constant, (; value,
            node=_brm_constant_with(_brm_rebind_value(e.const_.node, df), Some(value))),
            e.raw_ref, false)
    elseif e.kind === :total_basis
        freeze || throw(ArgumentError("total-coefficient replay requires freeze_constants=true; rebuild the model to fit a different population/random design basis"))
        new_data[key] = copy(e.const_)
        new_preproc[key] = e
    elseif e.kind === :total_group_design
        freeze || throw(ArgumentError("total-coefficient replay requires freeze_constants=true; rebuild the model to fit different group-level predictors"))
        _sb_total_check_group_design(e, df)
        new_data[key] = copy(e.const_.W)
        new_preproc[key] = e
    elseif e.kind === :s2z_weights
        # One row per fitted level. The block's own `:group_index` record
        # re-codes the replay rows through those frozen levels and refuses an
        # unseen one, so a replay over any subset of them keeps every weight.
        freeze || throw(ArgumentError("S2Z replay requires freeze_constants=true; centering weights are fitted-level quantities"))
        new_data[key] = copy(e.const_.rho)
        new_preproc[key] = e
    elseif e.kind === :zscale || e.kind === :standardize ||
           e.kind === :center || e.kind === :protect
        replay_and_bind(_sb_rematerialize_vec(e.raw_ref, df))
    elseif e.kind === :missing_response
        fitted = e.const_
        fitted_totals = get(fitted, :totals, nothing)
        plan = _brm_missing_response_plan(e.raw_ref, _brm_df_column(df, e.raw_ref);
                                          prefix="sbimpl: reprocess",
                                          totals=_sb_mi_replay_totals(fitted_totals, df))
        if haskey(fitted, :lower_bound)
            _brm_validate_lower_completion(plan, _brm_effective_lower(
                _sb_rematerialize_vec(fitted.lower_bound, df), fitted.lower_floor))
        elseif !get(fitted, :lower_bounded, false)
            _brm_validate_positive_residuals(plan)
        end
        if freeze && (plan.observed_indices != fitted.observed_indices ||
                      plan.missing_indices != fitted.missing_indices ||
                      _sb_mi_totals_layout(plan.totals) != _sb_mi_totals_layout(fitted_totals))
            throw(ArgumentError("sbimpl: reprocess: `mi($(e.raw_ref))` needs the " *
                "same fitted missing-row positions when freeze_constants=true; " *
                "reordering or changing the mask would reassign fitted missing " *
                "coordinates. Rebuild for a new fit or use freeze_constants=false."))
        end
        _brm_mi_grouped(plan.totals) == _brm_mi_grouped(fitted_totals) || throw(ArgumentError(
            "sbimpl: reprocess: `mi($(e.raw_ref))::shares(…)`: the fit's groups " *
            (_brm_mi_grouped(fitted_totals) ? "had" : "had no") * " missing entries and " *
            "the replay's " * (_brm_mi_grouped(plan.totals) ? "have" : "have none") *
            "; that is another program: rebuild the model on this data"))
        new_data[key] = plan.observed_values
        new_data[fitted.observed_key] = plan.observed_indices
        new_data[fitted.missing_key] = plan.missing_indices
        union!(handled, (fitted.observed_key, fitted.missing_key))
        _brm_mi_grouped(plan.totals) &&
            union!(handled, Base.values(_sb_bind_mi_totals!(new_data, e.raw_ref, plan)))
        new_preproc[key] = _sb_missing_preproc(plan, fitted.observed_key, fitted.missing_key)
        if get(fitted, :lower_bounded, false)
            entry = new_preproc[key]
            new_preproc[key] = PreprocEntry(entry.kind,
                merge(entry.const_, (; lower_bounded=true)), entry.raw_ref, true)
        end
        if haskey(fitted, :lower_bound)
            entry = new_preproc[key]
            new_preproc[key] = PreprocEntry(entry.kind, merge(entry.const_,
                (; fitted.lower_bound, fitted.lower_floor)), entry.raw_ref, true)
        end
    elseif e.kind === :missing_center || e.kind === :missing_standardize ||
           e.kind === :missing_zscale
        fit = freeze ? e.const_.fit : _sb_mi_transform_constants(
            e.kind, e.raw_ref, _sb_mi_training_values(e.raw_ref, df))
        new_data[key] = fit.mean
        new_data[e.const_.scale_key] = fit.scale
        push!(handled, e.const_.scale_key)
        new_preproc[key] = PreprocEntry(e.kind,
            (; fit, scale_key=e.const_.scale_key), e.raw_ref, false)
    elseif e.kind === :interaction
        left_key, right_key = e.raw_ref
        haskey(new_data, left_key) || error(
            "sbimpl: reprocess: interaction `$key` is missing regenerated operand `$left_key`")
        haskey(new_data, right_key) || error(
            "sbimpl: reprocess: interaction `$key` is missing regenerated operand `$right_key`")
        replay_and_bind((new_data[left_key], new_data[right_key]);
                        prefix="sbimpl: reprocess: interaction `$key`")
    elseif e.kind === :matrix_predictor
        raw = _brm_check_matrix_width(_brm_df_column(df, e.raw_ref), e.raw_ref, e.const_)
        new_data[key] = raw isa Matrix{Float64} ? raw : Matrix{Float64}(raw)
        new_preproc[key] = e
    elseif e.kind === :population_factor_dummy
        raw = _brm_df_column(df, e.raw_ref)
        raw isa AbstractVector || error(
            "sbimpl: reprocess: categorical population predictor " *
            "`$(e.raw_ref)` must be a vector, got $(typeof(raw))")
        replay_and_bind(raw)
    elseif e.kind === :group_index
        raw = _brm_df_column(df, e.raw_ref)
        raw isa AbstractVector || error(
            "sbimpl: reprocess: random-effects grouping column `$(e.raw_ref)` " *
            "must be a vector, got $(typeof(raw))")
        # A joined `|ID|` block's columns refit their joint levels together; its
        # redrawn columns, the labels they name together (`_sb_joint_redraw_data`).
        joint = haskey(e.const_, :columns) ?
            (; columns=e.const_.columns, id=e.const_.id) : (;)
        redraw = get(e.const_, :redraw, nothing)
        refit_joint() = _brm_joint_levels([c => _brm_df_column(df, c) for c in joint.columns];
                                          id=joint.id, prefix="sbimpl: reprocess")
        levels = freeze ? e.const_.levels : isempty(joint) ? _brm_fit_levels(raw) :
            isnothing(redraw) ? refit_joint() : _sb_joint_redraw_levels(redraw, joint.id, df)
        idx = _sb_apply_group_levels(levels, raw, e.raw_ref)
        new_data[key] = idx
        new_data[e.const_.n_groups_key] = length(levels)
        push!(handled, e.const_.n_groups_key)
        if !isnothing(redraw)
            freeze || (redraw = merge(redraw, (; joint_levels=refit_joint())))
            for (k, v) in _sb_joint_redraw_data(redraw, levels)
                new_data[k] = v
                push!(handled, k)
            end
            joint = merge(joint, (; redraw))
        end
        strata = haskey(e.const_, :by) ?
            _sb_reprocess_strata!(new_data, handled, e, idx, df, freeze) : (;)
        new_preproc[key] = PreprocEntry(
            :group_index, (; levels, n_groups_key=e.const_.n_groups_key, joint...,
                           strata...),
            e.raw_ref, true)
    elseif e.kind === :ranef_factor_dummy
        source = _sb_factor_source_column(e.raw_ref)
        raw = _sb_factor_replay_values(e.raw_ref, df)
        raw isa AbstractVector || error(
            "sbimpl: reprocess: categorical random-effect predictor `$source` " *
            "must be a vector, got $(typeof(raw))")
        levels = freeze ? e.const_.levels : _sb_factor_refit_levels(e.raw_ref, raw)
        length(levels) == e.const_.n_levels || error(
            "sbimpl: reprocess: categorical random-effect predictor `$source` " *
            "has $(length(levels)) levels, but the fitted design has " *
            "$(e.const_.n_levels). Preserve the fitted level count or rebuild " *
            "the model.")
        idx = _brm_apply_levels(levels, raw)
        new_data[key] = Float64[i == e.const_.level ? 1.0 : 0.0 for i in idx]
        new_preproc[key] = PreprocEntry(
            :ranef_factor_dummy,
            (; levels, level=e.const_.level, n_levels=e.const_.n_levels),
            e.raw_ref, true)
    elseif e.kind in (:joint_response, :joint_missing_response)
        names = Tuple(e.raw_ref)
        names == Tuple(e.const_.outcomes) || error(
            "sbimpl: reprocess: joint-response provenance for `$key` changed " *
            "outcome order")
        columns = map(names) do outcome
            NamedColumn(outcome, DataColumn(_brm_df_column(df, outcome)))
        end
        impute = e.kind === :joint_missing_response
        joint = JointResponseColumn(columns, impute)
        values = _brm_joint_response_values(joint; prefix="sbimpl: reprocess", allow_imputation=impute)
        nobs = length(values)
        if impute
            plan = _brm_joint_missing_plan(joint; prefix="sbimpl: reprocess")
            if freeze && (nobs != e.const_.nobs ||
                          plan.missing_indices != e.const_.missing_indices)
                throw(ArgumentError("sbimpl: reprocess: imputed joint block needs the " *
                    "same fitted missing-row positions and row count when freeze_constants=true"))
            end
            new_data[e.const_.obs_key] = plan.observed_values
            new_data[e.const_.jobs_key] = plan.observed_indices
            new_data[e.const_.jmis_key] = plan.missing_indices
            union!(handled, (e.const_.obs_key, e.const_.jobs_key, e.const_.jmis_key))
            updated = merge(e.const_, (; nobs, missing_indices=copy(plan.missing_indices)))
            new_preproc[key] = PreprocEntry(e.kind, updated, e.raw_ref, true)
        end
        for source in e.const_.mean_sources
            source_values = _brm_df_column(df, source)
            source_values isa AbstractVector || error(
                "sbimpl: reprocess: joint-response mean source `$source` must " *
                "be a vector, got $(typeof(source_values))")
            length(source_values) == nobs || error(
                "sbimpl: reprocess: joint-response mean source `$source` has " *
                "$(length(source_values)) rows, but the aligned outcomes have " *
                "$nobs rows")
        end
        new_data[key] = values
        new_data[e.const_.n_key] = nobs
        push!(handled, e.const_.n_key)
        impute || (new_preproc[key] = e)
    elseif e.kind === :axis_extent
        # The row count of a model-scope `ragged(x, group)` axis that sizes `x`,
        # or of an `mi(y)` column that sizes an intercept-only predictor.
        new_data[key] = _sb_reprocess_column_length(df, e.raw_ref, "row axis")
        new_preproc[key] = e
    elseif e.kind === :declared_extent
        new_data[key] = freeze ? e.const_ : _sb_refit_extent(key, e, df)
        new_preproc[key] = PreprocEntry(:declared_extent, new_data[key], e.raw_ref, true)
    elseif e.kind === :family_by_code
        scalars = _sb_hook_scalar_columns!(Dict{Symbol,Any}(), e.raw_ref)
        freeze || filter!(field -> !_brm_df_has_column(df, first(field)), scalars)
        codes = _brm_data_value(_brm_rebind_value(e.raw_ref, _BRMReplayData(df, scalars)))
        target = e.const_.target
        n = codes isa AbstractVector ? length(_brm_df_has_column(df, target) ?
            _brm_df_column(df, target) : codes) : nothing
        _brm_family_by_check_code(target, codes, e.const_.n_laws, n; prefix="sbimpl: reprocess")
        new_data[key] = codes isa AbstractVector ? collect(Int, codes) : Int(codes)
        new_preproc[key] = e
    elseif e.kind === :prior_constant
        value, law = e.const_
        if !freeze
            constants, law = _sb_refit_prior_constants(e.raw_ref, law, df)
            value = constants[key]
        end
        new_data[key] = copy(value)
        new_preproc[key] = PreprocEntry(:prior_constant, (; value, law), e.raw_ref, true)
    elseif e.kind === :kernel_subject_count
        if e.const_ isa NamedTuple && get(e.const_, :from_data_length, false)
            # No-random-effects panel: the subject count is the pre-grouped
            # per-subject column's length, not a unique-label count. Any of the
            # plate's per-subject columns gives it; a forecast frame has no
            # response column. A record without `columns` names one column.
            columns = get(e.const_, :columns, (e.raw_ref,))
            found = findfirst(c -> _brm_df_has_column(df, c), columns)
            isnothing(found) && error(
                "sbimpl: reprocess: kernel(...) counts its subjects from a per-subject ",
                "column, but the new data carries none of `", join(columns, "`, `"),
                "`; include at least one of them.")
            column = columns[found]
            new_data[key] = column === get(e.const_, :first_axis, nothing) ?
                size(_brm_df_column(df, column), 1) :
                _sb_reprocess_column_length(df, column, "kernel per-subject column")
        else
            subjects = _sb_reprocess_kernel_cells(df, e.raw_ref, e.const_; freeze)
            new_data[key] = length(subjects)
        end
        new_preproc[key] = e
    elseif e.kind === :kernel_ragged
        arg_name, event_group, _ = e.raw_ref
        (; event_groups, rows) = _sb_reprocess_kernel_rows(df, e, freeze)
        if e.const_.is_lp
            new_data[key] = rows
        else
            flat = _brm_df_column(df, arg_name)
            # Whole rows of a data matrix (`X[p, :]`): one matrix per cell.
            matrix_rows = get(e.const_, :matrix_rows, false)
            flat isa (matrix_rows ? AbstractMatrix : AbstractVector) || error(
                "sbimpl: reprocess: kernel ragged source `$arg_name` must be a " *
                "$(matrix_rows ? "matrix" : "vector"), got $(typeof(flat))")
            size(flat, 1) == length(event_groups) || error(
                "sbimpl: reprocess: kernel ragged source `$arg_name` has " *
                "$(size(flat, 1)) rows but grouping column `$event_group` has " *
                "$(length(event_groups)); they must describe the same event axis.")
            into = get(e.const_, :into, nothing)
            isnothing(into) || (flat = _brm_kernel_rebase_index(
                arg_name, flat, event_group, event_groups,
                into, _brm_df_column(df, into); prefix="sbimpl: reprocess"))
            new_data[key] = matrix_rows ? [flat[r, :] for r in rows] :
                _brm_gather_cells(flat, rows)
        end
        new_preproc[key] = e
    elseif e.kind === :multi_membership
        group_names = e.raw_ref.groups
        weight_names = e.raw_ref.weights
        raw_groups = Tuple(_brm_df_column(df, n) for n in group_names)
        raw_weights = isnothing(weight_names) ? nothing :
                      Tuple(_brm_df_column(df, n) for n in weight_names)
        levels = freeze ? e.const_.levels : nothing
        prepared = _sb_prepare_mm(raw_groups, raw_weights, e.const_.normalize;
                                  levels, group_names, weight_names)
        new_data[key] = prepared.group_idx
        new_data[e.const_.weight_key] = prepared.weights
        new_data[e.const_.n_groups_key] = length(prepared.levels)
        new_data[e.const_.n_obs_key] = prepared.n_obs
        new_data[e.const_.n_memberships_key] = prepared.n_memberships
        for owned in (e.const_.weight_key, e.const_.n_groups_key,
                      e.const_.n_obs_key, e.const_.n_memberships_key)
            push!(handled, owned)
        end
        const_ = merge(e.const_, (; levels=prepared.levels))
        new_preproc[key] = PreprocEntry(:multi_membership, const_, e.raw_ref, true)
    elseif e.kind === :spline
        replay_and_bind(_brm_df_column(df, e.raw_ref))
    elseif e.kind === :tensor_spline
        _sb_check_replay_settings(df, :t2, get(e.const_, :setting_fields, ()))
        axes = _sb_gp_axes_from_df(df, e.raw_ref, :t2)
        replay_and_bind(axes)
    elseif e.kind === :gp
        axes = _sb_gp_axes_from_df(df, e.raw_ref, :gp)
        replay_and_bind(axes)
    elseif e.kind === :space_periodic_hsgp
        c = e.const_
        _sb_check_replay_settings(df, :hsgp, c.setting_fields)
        D = length(e.raw_ref) - 1
        spatial_axes = Tuple(collect(Float64, _brm_df_column(df, e.raw_ref[j]))
            for j in 1:D)
        n_locations = length(first(spatial_axes))
        all(x -> length(x) == n_locations, spatial_axes) || error(
            "sbimpl: reprocess: spatial HSGP axes must have equal lengths")
        _brm_check_hsgp_domain(c.fits, spatial_axes; prefix="sbimpl: reprocess")
        time = collect(Float64, _brm_df_column(df, last(e.raw_ref)))
        at = _brm_df_column(df, c.at)
        at isa AbstractVector{<:Integer} &&
            all(i -> 1 <= i <= n_locations, at) &&
            length(at) == length(time) || error(
            "sbimpl: reprocess: `at=` must map each periodic row to a spatial row")
        space = _brm_hsgp_basis_state(spatial_axes, c.K[1:end-1],
            :exp_quad, true, nothing; fits=c.fits, orthogonal=c.orthogonal,
            projection=freeze ? c.projection : nothing)
        periodic = _brm_hsgp_basis_state((time,), (last(c.K),),
            :periodic, true, c.period)
        new_data[key] = space.PHI
        new_data[c.keys.omega2_space] = space.omega2
        new_data[c.keys.PHI_period] = periodic.PHI
        new_data[c.keys.harmonics] = periodic.harmonics
        new_data[c.keys.rho_lower] = Float64[space.rho_lower, periodic.rho_lower]
        new_data[c.at] = collect(Int, at)
        foreach(k -> push!(handled, k),
            (c.keys.omega2_space, c.keys.PHI_period, c.keys.harmonics,
             c.keys.rho_lower, c.at))
        new_preproc[key] = PreprocEntry(:space_periodic_hsgp,
            merge(c, (; projection=space.projection)), e.raw_ref, false)
    elseif e.kind === :hsgp_level_value
        c = e.const_
        levels = new_preproc[c.idx_key].const_.levels
        raw = _brm_df_column(df, e.raw_ref)
        values = _brm_hyper_level_values(e.raw_ref, raw, c.group, levels,
            new_data[c.idx_key]; fitted=freeze ? c : nothing)
        new_data[key] = values
        new_preproc[key] = PreprocEntry(e.kind, merge(c, (; levels, values)), e.raw_ref, false)
    elseif e.kind === :hsgp && get(e.const_, :cov, :exp_quad) === :periodic
        _sb_check_replay_settings(df, :hsgp, get(e.const_, :setting_fields, ()))
        replay_and_bind(_sb_hsgp_replay_input(df, e; allow_empty=true))
    elseif e.kind === :hsgp
        _sb_check_replay_settings(df, :hsgp, get(e.const_, :setting_fields, ()))
        input = _sb_hsgp_replay_input(df, e;
            allow_empty=!isnothing(get(e.const_, :domain_fits, nothing)))
        projection_sources = get(e.const_, :projection_sources, ())
        input = merge(input, (; projection_groups=map(
            source -> _brm_df_column(df, source), projection_sources)))
        # A `by=` term's projection reads the replay rows' level codes, which
        # its grouping record (replayed first) has just written.
        level_index = get(e.const_, :level_index, nothing)
        isnothing(level_index) || (input = merge(input, (; group=(;
            idx=new_data[level_index.idx_key],
            new_preproc[level_index.idx_key].const_.levels))))
        replay_and_bind(input)
    elseif e.kind === :categorical_outcome
        v = _brm_df_column(df, e.raw_ref)
        fitted_levels = e.const_.levels
        expected_n_levels = e.const_.n_levels
        levels = freeze ? fitted_levels : _brm_fit_levels(v)
        length(levels) == expected_n_levels || error(
            "sbimpl: reprocess: categorical outcome `$key` has $(length(levels)) levels, " *
            "but the fitted `CategoricalLogit` has $expected_n_levels. " *
            "Preserve the fitted level set/order or rebuild the model with one " *
            "linear predictor per non-reference class.")
        new_data[key] = _brm_apply_levels(levels, v)
        # A class block's class count is Stan data too.
        count = get(e.const_, :count, nothing)
        isnothing(count) || (new_data[count] = expected_n_levels - 1)
        new_preproc[key] = PreprocEntry(:categorical_outcome,
            isnothing(count) ? (; levels, n_levels=expected_n_levels) :
                (; levels, n_levels=expected_n_levels, count),
            e.raw_ref, true)
    elseif e.kind === :ordinal_outcome
        v = _brm_df_column(df, e.raw_ref)
        fitted_levels = e.const_.levels
        expected_n_levels = e.const_.n_levels
        levels = freeze ? fitted_levels : _brm_fit_levels(v)
        length(levels) == expected_n_levels || error(
            "sbimpl: reprocess: ordinal outcome `$key` has $(length(levels)) levels, " *
            "but the fitted `Ordinal` model has $expected_n_levels. Preserve the " *
            "fitted ordered level set or rebuild the model.")
        new_data[key] = _brm_apply_levels(levels, v)
        new_preproc[key] = PreprocEntry(
            :ordinal_outcome, (; levels, n_levels=expected_n_levels),
            e.raw_ref, true)
    elseif e.kind === :coarsened_upper
        # The upper labels of `coarsened` evidence, coded against the levels of
        # its response column (`e.const_.lower`), never against their own.
        lower = _brm_df_column(df, e.const_.lower)
        levels = freeze ? e.const_.levels : _brm_fit_levels(lower)
        length(levels) == e.const_.n_levels || error(
            "sbimpl: reprocess: coarsened ordinal outcome `$(e.const_.lower)` has " *
            "$(length(levels)) levels, but the fitted `Ordinal` model has " *
            "$(e.const_.n_levels). Preserve the fitted ordered level set or rebuild the model.")
        _, hi = _brm_coarsened_codes(e.const_.lower, levels, lower,
            _brm_df_column(df, e.raw_ref); prefix="sbimpl: reprocess")
        new_data[key] = hi
        new_preproc[key] = PreprocEntry(:coarsened_upper,
            (; levels, n_levels=e.const_.n_levels, lower=e.const_.lower),
            e.raw_ref, true)
    elseif e.kind === :ordinal_threshold_predictor
        v = _brm_df_column(df, e.raw_ref)
        v isa AbstractVector{<:Real} || error(
            "sbimpl: reprocess: ordinal threshold predictor `$key` must be numeric, " *
            "got $(typeof(v))")
        all(isfinite, v) || error(
            "sbimpl: reprocess: ordinal threshold predictor `$key` contains " *
            "non-finite values")
        new_data[key] = collect(Float64, v)
        new_preproc[key] = e
    elseif e.kind === :observation_weight
        raw = _brm_df_column(df, e.raw_ref)
        # An omitted response has no values to match the weights against.
        response = _brm_df_has_column(df, e.const_.response) ?
            _brm_df_column(df, e.const_.response) : nothing
        isnothing(response) || response isa AbstractVector || error(
            "sbimpl: reprocess: weighted response `$(e.const_.response)` must " *
            "be a vector, got $(typeof(response))")
        new_data[key] = _brm_prepare_observation_weight_values(
            e.const_.kind, raw, isnothing(response) ? nothing : length(response),
            e.const_.response, e.raw_ref; prefix="sbimpl: reprocess")
        new_preproc[key] = e
    elseif e.kind === :interval_censored_predictor
        x_name, upper_name = e.raw_ref
        plan = _sb_interval_censored_predictor_plan(
            x_name, _brm_df_column(df, x_name),
            upper_name, _brm_df_column(df, upper_name), e.const_.lower)
        new_data[key] = plan.x_exact
        new_data[e.const_.lower_key] = plan.x_lower
        new_data[e.const_.upper_key] = plan.x_upper
        new_data[e.const_.exact_index_key] = plan.Jexact
        new_data[e.const_.interval_index_key] = plan.Jinterval
        for owned in (e.const_.lower_key, e.const_.upper_key,
                      e.const_.exact_index_key, e.const_.interval_index_key)
            push!(handled, owned)
        end
        new_preproc[key] = e
    elseif e.kind === :factor || e.kind === :mo
        v = _sb_factor_replay_values(e.raw_ref, df)
        levels = freeze ? e.const_ : _sb_factor_refit_levels(e.raw_ref, v)
        new_data[key] = _brm_apply_levels(levels, v)   # errors loudly on an unseen level
        new_preproc[key] = PreprocEntry(e.kind, levels, e.raw_ref, true)
        if e.kind === :factor
            # The `<x>_n_levels` count key co-emitted by `_sb_emit_cat!`: frozen
            # training count under freeze=true, re-counted under freeze=false.
            n_name = Symbol(_sb_factor_block(e.raw_ref), :_n_levels)
            new_data[n_name] = length(levels)
            push!(handled, n_name)
        end
    elseif e.kind === :mo_alpha
        # A monotonic term's concentration (`_sb_mo_alpha!`), over the levels its
        # column replays with: the fitted ones, or under `freeze_constants=false`
        # the new frame's. One concentration for every level follows the count; a
        # per-level one must match it.
        v = _sb_factor_replay_values(e.raw_ref, df)
        levels = freeze ? e.const_.levels : _sb_factor_refit_levels(e.raw_ref, v)
        alpha, k = e.const_.alpha, length(levels) - 1
        if length(alpha) != k
            allequal(alpha) || error("sbimpl: reprocess: `$key` holds a Dirichlet " *
                "concentration for $(length(alpha) + 1) levels of `$(e.raw_ref)`, but " *
                "the replay has $(k + 1); give `simplex(...)` one concentration for " *
                "every level, or rebuild the model")
            alpha = fill(first(alpha), k)
        end
        new_data[key] = alpha
        new_preproc[key] = PreprocEntry(:mo_alpha, (; levels, alpha), e.raw_ref, true)
    elseif e.kind === :ragged_gather || e.kind === :ragged_rows
        # Written only by the formula-level `ragged(y, group) ~ …` observation,
        # which `@brm` refuses since 570403f6 (todo `1nfukuv`).
        error("sbimpl: reprocess: `$key` was gathered by a formula-level " *
            "`ragged(y, group) ~ …` observation, a spelling BRM retired in " *
            "570403f6; this model was built by an older BRM. Rebuild it with the " *
            "observation in its `@plate` cell (`y[rows[i]] ~ …`) and refit.")
    elseif e.kind === :latent_rows
        columns = _sb_replay_latent_columns(e, df)
        term = e.const_.term
        if freeze
            _sb_check_latent_rows(e, columns)
        elseif term in (:ar, :dar)
            columns = map((source, raw) -> _brm_ar_time(term === :dar ? dar : ar,
                source, raw; prefix="sbimpl: reprocess"), e.raw_ref, columns)
        end
        new_preproc[key] = freeze ? e : PreprocEntry(:latent_rows,
            (; term, columns=map(copy, columns)), e.raw_ref, true)
    elseif e.kind === :rw
        # `rw(time)`: a forecast appends steps past the fitted grid; each row
        # reads its own point.
        raw = _brm_df_column(df, e.raw_ref)
        raw isa AbstractVector || error("sbimpl: reprocess: `rw` time column must be a vector")
        all(isfinite, raw) || error("sbimpl: reprocess: `rw` time axis must be finite")
        steps, n_new = _sb_walk_replay_grid(e.const_.steps, collect(Float64, raw), :rw, freeze)
        time_idx = [searchsortedfirst(steps, Float64(v)) for v in raw]
        k = e.const_.keys
        new_data[k.n_steps] = length(steps) - n_new
        _sb_walk_new_steps!(new_data, handled, k, n_new, :rw)
        new_data[k.time_idx] = time_idx
        push!(handled, k.n_steps)
        # a forecast's record keeps the fitted grid: its parameters stay the fit's
        new_preproc[key] = freeze ? e :
            PreprocEntry(:rw, merge(e.const_, (; steps)), e.raw_ref, true)
    elseif e.kind === :gmrf
        _sb_replay_gmrf!(new_data, new_preproc, handled, key, e, df, freeze)
    elseif e.kind === :car
        # `car(area; edges=..., nodes=..., type=...)`: frozen, the graph and its
        # numbering are constants of the fit and each row must name a fitted
        # area; fresh, the graph is rebuilt from the new area and edge columns,
        # and from the new `nodes=` column when the term declares one.
        area_col, from_col, to_col = e.raw_ref[1], e.raw_ref[2], e.raw_ref[3]
        nodes_col = length(e.raw_ref) > 3 ? e.raw_ref[4] : nothing
        area_raw = _brm_df_column(df, area_col)
        area_raw isa AbstractVector || error("sbimpl: reprocess: `car` area column must be a vector")
        k = e.const_.keys
        labels = _brm_car_labels(area_raw, "area")
        graph = freeze ? e.const_.graph : _sb_car_graph_record(_brm_car_graph(labels,
            _brm_car_labels(_brm_df_column(df, from_col), "edge"),
            _brm_car_labels(_brm_df_column(df, to_col), "edge"),
            nodes_col === nothing ? nothing :
                _brm_car_labels(_brm_df_column(df, nodes_col), "node")))
        row_idx = _brm_car_row_idx(graph.nodes, labels; prefix="sbimpl: reprocess")
        _sb_car_data!(new_data, k, merge(graph, (; row_idx)))
        foreach(other -> push!(handled, other), Base.values(k))
        # the edge and node columns feed only the graph; a frozen replay needs none
        push!(handled, from_col, to_col)
        nodes_col === nothing || push!(handled, nodes_col)
        new_preproc[key] = PreprocEntry(:car, merge(e.const_, (; graph)), e.raw_ref, true)
    elseif e.kind === :cdar
        # `cdar(step; by=group, cor=C)`: levels and `L` (if any) are frozen from the fit (the
        # correlation is a hyperparameter of the term — rebuild the model to change
        # it or the level set); a forecast appends steps past the fitted grid, and a
        # resample replay (`resample_groups` naming the `by` column) redraws every
        # level its rows name, fitted or not (`_sb_cdar_redraw!`).
        step_col, group_col = e.raw_ref
        step_raw = _brm_df_column(df, step_col)
        group_raw = _brm_df_column(df, group_col)
        (step_raw isa AbstractVector && group_raw isa AbstractVector) || error(
            "sbimpl: reprocess: `cdar` step and group columns must be vectors")
        all(isfinite, step_raw) || error("sbimpl: reprocess: `cdar` step axis must be finite")
        steps, n_new = _sb_walk_replay_grid(e.const_.steps, step_raw, :cdar, freeze)
        k = e.const_.keys
        step_idx, group_idx = if get(e.const_, :resample, false)
            _sb_cdar_redraw!(new_data, handled, e, df, step_raw, steps, group_raw)
        else
            # the fitted levels' coordinates are the replay's; a level the fit did
            # not see has none, and `resample_groups` draws it
            _sb_cdar_redraw_none!(new_data, handled, k, length(e.const_.groups))
            _brm_cdar_indices(step_raw, steps, group_raw, e.const_.groups;
                              prefix="sbimpl: reprocess", by=group_col)
        end
        new_data[k.n_groups] = length(e.const_.groups)
        new_data[k.n_steps] = length(steps) - n_new
        _sb_walk_new_steps!(new_data, handled, k, n_new, :cdar)
        # independent levels (`_sb_cdar_iid`) have no factor key
        haskey(k, :L) && (new_data[k.L] = e.const_.L; push!(handled, k.L))
        new_data[k.group_idx] = group_idx
        new_data[k.step_idx] = step_idx
        for other in (k.n_groups, k.n_steps, k.group_idx)
            push!(handled, other)
        end
        # a forecast's record keeps the fitted grid: its parameters stay the fit's
        new_preproc[key] = freeze ? e :
            PreprocEntry(:cdar, merge(e.const_, (; steps)), e.raw_ref, true)
    else
        error("sbimpl: reprocess: unknown preproc kind `$(e.kind)` for key `$key`")
    end
    push!(handled, key)
    nothing
end

# A replay frame's columns, read the way population-design replay reads data.
struct _SBTotalReplayData{D}
    df::D
end
Base.getindex(d::_SBTotalReplayData, key::Symbol) = _brm_df_column(d.df, key)
Base.get(d::_SBTotalReplayData, key::Symbol, default) =
    _brm_df_has_column(d.df, key) ? _brm_df_column(d.df, key) : default

# A replay keeps the fitted totals, which already contain each group's
# group-level predictor values (`W`). Every replay row must therefore carry its
# group's fitted value: a changed value has no representation in the totals.
function _sb_total_check_group_design(e::PreprocEntry, df)
    record = e.const_
    isempty(record.columns) && return nothing
    group = record.group
    raw = _brm_df_column(df, group)
    raw isa AbstractVector || error(
        "sbimpl: reprocess: random-effects grouping column `$group` must be a " *
        "vector, got $(typeof(raw))")
    idx = _sb_apply_group_levels(record.levels, raw, group)
    data = _SBTotalReplayData(df)
    cache = Dict{Symbol,Vector{Float64}}()
    for entry in record.columns
        x = _brm_replay_population_column(entry.column, data, cache)
        z = _brm_replay_population_column(entry.slope, data, cache)
        for (r, g) in pairs(idx)
            expected = (isnothing(z) ? 1.0 : z[r]) * record.W[g, entry.position]
            isapprox(x[r], expected; rtol=1e-12) && continue
            error("sbimpl: reprocess: population column `$(entry.column.label)` of " *
                  "`$(e.raw_ref)` is integrated into the exact `$group` totals as a " *
                  "group-level predictor, so the fitted totals already contain its value " *
                  "for every `$group` level. Row $r (level `$(record.levels[g])`) has " *
                  "$(x[r]), but the fit implies $expected. A changed group-level value " *
                  "has no representation in the fitted totals; refit, or use " *
                  "`generative_plan(plan, new_df)` and `transport_draws` for new groups.")
        end
    end
    nothing
end

# The scalar data columns a recorded term reads (a `name = constant(expr)` or a
# scalar field of the data), by name, with their fitted values.
_sb_hook_scalar_columns!(out, x) = _sb_hook_scalar_columns!(out, x, _BRMVisitedDeclarations())
_sb_hook_scalar_columns!(out, _x, _seen) = out
_sb_hook_scalar_columns!(out, x::Union{Tuple,NamedTuple}, seen) =
    (foreach(v -> _sb_hook_scalar_columns!(out, v, seen), x); out)
_sb_hook_scalar_columns!(out, x::ExprColumn, seen) =
    (_sb_hook_scalar_columns!(out, getargs(x), seen);
     _sb_hook_scalar_columns!(out, values(getkwargs(x)), seen); out)
function _sb_hook_scalar_columns!(out, x::NamedColumn, seen)
    payload = parent(x)
    if payload isa DataColumn
        value = parent(payload)
        value isa AbstractArray || (out[name(x)] = value)
    elseif !(payload isa MissingColumn) && _brm_first_visit!(seen, x)
        _sb_hook_scalar_columns!(out, payload, seen)
    end
    out
end

# A declared length on a refit replay: its expression over the new data, where a
# scalar field the new data omits keeps its fitted value.
function _sb_refit_extent(key, e::PreprocEntry, df)
    scalars = _sb_hook_scalar_columns!(Dict{Symbol,Any}(), e.raw_ref)
    filter!(field -> !_brm_df_has_column(df, first(field)), scalars)
    value = _brm_data_value(_brm_rebind_value(e.raw_ref, _BRMReplayData(df, scalars)))
    value isa Real && isinteger(value) && value >= 0 || error(
        "sbimpl: reprocess: the declared length `$key = $(e.raw_ref)` must be a " *
        "nonnegative integer on the new data; got `$(repr(value))`.")
    Int(value)
end

# Re-invoke one recorded consumer term (`_sb_claim_submodel!`) on the replay
# frame `df` and take every key it wrote from that call. Its vector columns
# come from `df`. Its scalar columns follow the rule for the model's other
# scalars: the fitted value, or with `freeze=false` the constant re-evaluated
# in step 1 and a scalar field `df` supplies. The fitted program applies only
# if the hook emits the same statements and writes the same keys.
function _sb_reprocess_submodel_hook!(new_data, new_preproc, handled, key::Symbol,
                                      e::PreprocEntry, sb::SBBRMI, df, freeze::Bool)
    record = e.const_
    term = "`$(record.target) ~ $(record.f isa Function ? nameof(record.f) : record.f)(...)`"
    scalars = _sb_hook_scalar_columns!(Dict{Symbol,Any}(), record.rhs)
    if !freeze
        for k in collect(keys(scalars))
            fitted = get(sb.preproc, k, nothing)
            if fitted isa PreprocEntry && fitted.kind === :constant
                scalars[k] = new_data[k]
            elseif _brm_df_has_column(df, k)
                delete!(scalars, k)
            end
        end
    end
    rhs = try
        _brm_rebind_value(record.rhs, _BRMReplayData(df, scalars))
    catch err
        err isa ErrorException || rethrow()
        error("sbimpl: reprocess: the custom term $term cannot read its columns ",
              "from the new DataFrame: ", err.msg)
    end
    stmts = Any[]
    scratch = Dict{Symbol,Any}(new_data)
    before = Dict{Symbol,Any}(scratch)
    claimed = _sb_submodel_rhs!(stmts, scratch, record.target, record.f, rhs)
    claimed === nothing && error(
        "sbimpl: reprocess: the custom term $term no longer claims its binding ",
        "on the new DataFrame (its `_sb_submodel_rhs!` method returned `nothing`).")
    stmts == record.statements || error(
        "sbimpl: reprocess: the custom term $term emits different statements on ",
        "the new DataFrame, so the fitted Stan program does not apply to it.\n",
        "fit:    ", join(record.statements, "; "), "\n",
        "replay: ", join(stmts, "; "), "\n",
        "Rebuild the SBBRMI from the new DataFrame (or use ",
        "`generative_plan(plan, new_df)`) instead.")
    written = Set{Symbol}(k for (k, v) in scratch if !haskey(before, k) || before[k] !== v)
    for k in record.keys
        # Dropped from the Stan data at build, or replayed by its own record.
        haskey(sb.data, k) || continue
        haskey(sb.preproc, k) && continue
        k in written || error(
            "sbimpl: reprocess: the custom term $term wrote data key `$k` for the ",
            "fit but not on the new DataFrame, so the fitted Stan program does not ",
            "apply to it.")
        new_data[k] = scratch[k]
        push!(handled, k)
    end
    new_preproc[key] = PreprocEntry(:submodel_hook,
        _SBSubmodelHookCall(record.f, record.target, rhs, record.keys, record.statements),
        e.raw_ref, e.dim_coupled)
    nothing
end

# A frozen replay cannot change a scalar upper bound of a floor-marked
# prior. Read the value Stan actually uses, including after a fresh replay.
# A declared constant already has a replay value of its own.
function _sb_frozen_hsgp_bound!(values, sb, df, entry)
    bound = get(entry.const_, :floor_upper, nothing)
    isnothing(bound) && return
    source = get(bound, :source, nothing)
    source isa NamedColumn && parent(source) isa DataColumn || return
    field = name(source)
    haskey(values, field) && return
    fitted = get(sb.data, field, nothing)
    fitted isa Real || return
    if _brm_df_has_column(df, field)
        supplied = _brm_df_column(df, field)
        isequal(supplied, fitted) || throw(ArgumentError(
            "sbimpl: reprocess: `$(bound.statement)` uses the fitted prior input " *
            "`$field = $(repr(fitted))`, but the new data supplies $(repr(supplied)). " *
            "Omit `$field` or use `freeze_constants=false` to change the prior."))
    else
        values[field] = fitted
    end
end

# A replay's data with every constant and every data-only assignment of the
# model (`_brm_resolve_data_assignments`) evaluated on its rows, so each record
# that reads one by name reads its replay value. A constant keeps its fitted
# value on a frozen replay and is evaluated again on a fresh one, the value its
# `:constant` record binds; an HSGP floor's upper bound
# (`_sb_hsgp_replay_input`) reads it by name, and the replay data need not
# carry it (snag `hsgp-floor-upper-ee87bb0c`). An assignment the replay rows
# cannot evaluate is absent from the replay data and raises its cause where
# something reads it.
function _sb_replay_data(sb::SBBRMI, df, freeze::Bool)
    prefix = "sbimpl: reprocess"
    inputs = Dict{Symbol,Any}()
    for (key, e) in sb.preproc
        e.kind === :constant || continue
        # A copy, as the record binds: the fitted array is never aliased.
        inputs[key] = copy(_sb_replayed_constant(key, e, df, freeze))
    end
    source = isempty(inputs) ? sb.parent :
        _brm_rebind_brmi(sb.parent, _BRMConstantSubstitution(inputs))
    # A data-only assignment may read the same omitted field as the prior.
    if freeze
        for (_, entry) in sb.preproc
            entry.kind === :hsgp && _sb_frozen_hsgp_bound!(inputs, sb, df, entry)
        end
    end
    base = _BRMReplayData(df, inputs)
    values = copy(inputs)
    for (key, op) in _brm_operation_entries(source)
        assignment = _brm_assignment_column(op)
        (assignment === nothing || hasproperty(df, key)) && continue
        value = try
            node = _brm_rebind_value(last(getargs(parent(assignment), 2)), base)
            _brm_data_assignment_value(node,
                _BRMDataAssignments(prefix; observed=_brm_observes_assignment(op)), Set{Symbol}())
        catch err
            _BRMReplayFailure(string(prefix, ": the replay data cannot evaluate ",
                "data-only assignment `", key, "`: ", sprint(showerror, err)))
        end
        (value isa _BRMReplayFailure || _brm_is_data_value(value)) && (values[key] = value)
    end
    isempty(values) ? df : _BRMReplayData(df, values)
end

# The replay's rows belong to this binding. Keep them beside the fitted
# records so iteration, re-emission and descriptions see exactly the fitted
# preprocessing keys and constants. A GenerativePlan copies both together.
struct _SBReplayPreproc <: AbstractDict{Symbol,PreprocEntry}
    records::Dict{Symbol,PreprocEntry}
    columns::Dict{Symbol,Any}
    freeze::Bool
end
# The generic AbstractDict copy would keep only the fitted records and
# lose the rows needed by an SBBRMI rebuilt with copy(replay.preproc).
Base.copy(p::_SBReplayPreproc) = _SBReplayPreproc(copy(p.records), copy(p.columns), p.freeze)
Base.length(p::_SBReplayPreproc) = length(p.records)
Base.iterate(p::_SBReplayPreproc, state...) = iterate(p.records, state...)
Base.getindex(p::_SBReplayPreproc, key) = p.records[key]
Base.haskey(p::_SBReplayPreproc, key) = haskey(p.records, key)
Base.get(p::_SBReplayPreproc, key, default) = get(p.records, key, default)

# The emitted data alone need not contain the fields of the within-group
# design (e.g. only a standardized column is sent to Stan). Keep no unrelated
# fields. The replay owns these arrays, including evaluated assignments.
function _sb_replay_preproc(records, sb, df, freeze, absent)
    any(e -> e.kind in (:group_index, :cdar, :rw), values(records)) || return records
    inputs = Dict{Symbol,Any}()
    seen = _BRMVisitedDeclarations()
    for (name, op) in _brm_operation_entries(sb.parent)
        _rk_raw_data_columns!(inputs, op, seen)
        isnothing(_brm_assignment_column(op)) || (inputs[name] = nothing)
    end
    columns = Dict{Symbol,Any}()
    for (name, value) in inputs
        if name in absent && value isa AbstractVector
            columns[name] = _BRMAbsentResponse{eltype(value)}(name)
        elseif _brm_df_has_column(df, name)
            columns[name] = getproperty(df, name)
        end
    end
    _SBReplayPreproc(records, columns, freeze)
end

# A constant's value on a replay. `_sb_replay_data` reads it first; its record
# and a replay within this one (`resample_groups` re-emits the model, then
# replays the result) take that value from the frame.
function _sb_replayed_constant(key::Symbol, e::PreprocEntry, df, freeze::Bool)
    value = _brm_replay_constant(df, key)
    isnothing(value) || return value
    freeze && return e.const_.value
    _brm_evaluate_constant(key, _brm_rebind_value(e.const_.node, df);
        prefix="sbimpl: reprocess")
end

# The data columns a response data source is read from, or `nothing` for one
# BRM derives from other columns (a fresh-covariate `keep`, an imputation
# split): its own column, a recoded ordinal column, the raw column a cell
# gathers through a grouping, or a joint response's outcome columns.
function _sb_response_columns(sb::SBBRMI, key::Symbol)
    e = get(sb.preproc, key, nothing)
    isnothing(e) && return (key,)
    e.kind === :ordinal_outcome && return (e.raw_ref,)
    e.kind === :kernel_ragged && !e.const_.is_lp && return (first(e.raw_ref),)
    e.kind in (:joint_response, :joint_missing_response) && return Tuple(e.raw_ref)
    nothing
end

# The response data sources `df` lacks a column of, each predicted given the
# fit by a replay onto it (a forecast). A derived response key or a scalar one
# is regenerated or kept by `reprocess` as before.
function _sb_absent_responses(sb::SBBRMI, df)
    absent = Set{Symbol}()
    for key in _sb_held_out_inventory(sb).sources
        columns = _sb_response_columns(sb, key)
        isnothing(columns) && continue
        haskey(sb.preproc, key) ||
            !(_sb_unmarked_value(sb, key, sb.data[key]) isa Number) || continue
        all(c -> _brm_df_has_column(df, c), columns) || push!(absent, key)
    end
    absent
end

function reprocess(plan::GenerativePlan, new_df; freeze_constants::Bool=true,
                   resample_groups=(), condition_groups=(;), resample_covariates=(),
                   held_out=plan.held_out)
    sb = SBBRMI(plan.parent, plan.model, plan.data, plan.preproc,
                copy(plan.held_out), plan.bindings)
    groups = _sb_resample_group_set(resample_groups)
    replayed = reprocess(sb, new_df; freeze_constants,
                         resample_groups=groups, condition_groups, resample_covariates, held_out)
    union!(groups, keys(condition_groups))
    _generative_plan(replayed, plan.builder,
                     isempty(groups) ? plan.cv_groups : groups)
end

"""
    restan_data(sb::SBBRMI, new_df; freeze_constants=true,
                resample_groups=(), condition_groups=(;), resample_covariates=(),
                held_out=<the fit's hold-outs>) -> Dict

Thin convenience over [`reprocess`](@ref): the prepared Stan **data dict** for
`new_df`, ready for a `param_constrain!` replay. Equivalent to
`stan_data(reprocess(sb, new_df; kwargs...))` with the same replay keywords.
Selecting `resample_groups` or `condition_groups` changes the Stan program. Call `reprocess`
when you need the corresponding `SBBRMI`/source as well as this data-only
convenience result.
See [`reprocess`](@ref) for the covered-terms list and error cases.
"""
restan_data(sb::SBBRMI, new_df; freeze_constants::Bool=true,
            resample_groups=(), condition_groups=(;), resample_covariates=(),
            held_out=sb.held_out) =
    stan_data(reprocess(sb, new_df; freeze_constants, resample_groups, condition_groups,
                        resample_covariates, held_out))

# ---- top-level op dispatch ---------------------------------------------------

# Declaration roles come from the common semantic model. Keep the retained
# source expression for Stan translation and extension hooks; its native
# geometry, emitted names and optimized SLIC layout remain backend concerns.
_sb_emit_prepared!(stmts, data, _node, key, source; kwargs...) =
    _sb_emit!(stmts, data, key, source; kwargs...)
function _sb_emit_prepared!(stmts, data, node::_BRMPreparedParameter, key, source; kwargs...)
    _, rhs = getargs(source, 2)
    _sb_emit_sampled_declaration!(stmts, data, key, getf(rhs), rhs)
end
function _sb_emit_sampled_declaration!(stmts, data, key, callable, rhs)
    # A law over a value read per subject (a `@plate` or kernel result, or data
    # grouped per subject) declares no parameter: no parameter has a ragged
    # shape. It observes a model-scope response with its column omitted, so it
    # emits the bound response's likelihood statement, per-subject argument
    # plates included (`_sb_grouped_argument!`). So does a law no parameter can
    # be sampled from (`_sb_observation_only_law`).
    (_sb_reads_grouped_value(rhs) || _sb_observation_only_law(callable, rhs)) &&
        return _sb_likelihood!(stmts, key, rhs, data)
    # An omitted `coarsened` response draws single categories from its base
    # `Ordinal`, as its fitted predictive draw does: no endpoint is conditioned
    # on, so the upper column is not read and may be omitted too.
    if callable === coarsened
        base = _brm_response_modifier_plan(rhs; prefix="sbimpl: `$key`", omitted=true).base
        return _sb_emit_sampled_declaration!(stmts, data, key, getf(base), base)
    end
    _sb_emit_data_prior!(stmts, data, key, callable, rhs) && return
    _sb_check_scalar_bounds(key, rhs)
    # A caller's `@lpxf` family is its own Stan family, whatever shape
    # `brm_distribution_type` declares for it, unless the caller gave it a
    # Stan translation of its own.
    (!_sb_has_stan_translation(callable) &&
     _sb_emit_custom_family_prior!(stmts, key, callable, rhs) ||
     _sb_emit_prior!(stmts, key, callable, rhs)) && (_sb_restricted_prior!(stmts[end]); return)
    error("sbimpl: sampled declaration `$key` has no Stan prior translation for `$callable`")
end
# One draw takes one bound per side: a bound of `x ~ D(...; lower, upper)`
# (`_brm_declares_bounds`) with a row axis is refused by the parameter's name, as
# RKBRMI's `_rk_parameter_bound` refuses it, before Stan reads it as a vector.
# A declared vector, `x[1:n] .~ restricted.(D, lo, hi)`, takes one per element.
function _sb_check_scalar_bounds(key, @nospecialize(rhs))
    rhs isa ExprColumn && _brm_declares_bounds(rhs) || return nothing
    for side in (:lower, :upper)
        bound = get(getkwargs(rhs), side, nothing)
        # Only a bound with a known row axis: a scalar summary (`mean(lo)`), one
        # entry (`lo[1]`) or a value whose axis is not measured here is left to
        # the law's own checks, as before.
        axis = bound isa AbstractColumn ? _sb_bound_axis(bound) : nothing
        axis isa NamedTuple && haskey(axis, :source) || continue
        error("SBBRMI: " * _brm_vector_bound_message(key, side, sprint(show, bound)))
    end
    nothing
end
# The row axis of a bound, or `nothing` where it cannot be measured. Measuring runs
# the calls that read data alone in Julia (`_rk_operand_axis`), but a bound may call
# what only Stan can run, a `@deffun`. The law decides such a bound, so a failed
# measurement refuses nothing (as in `_brm_quiet_probed_shape`).
function _sb_bound_axis(bound)
    try
        _rk_model_value_axis(bound, nothing)
    catch
        nothing
    end
end
# A law no parameter can be sampled from makes its sampled declaration an
# observation with its response omitted. It emits the bound response's
# likelihood statement, arguments and family spelling included, which
# StanBlocks forward-simulates from the fitted predictive law. `weighted` and
# `censored` wrap only observations (a censored law puts mass on its bounds),
# `interval_censored` supplies interval evidence rather than a parameter law,
# and Stan has no discrete parameters, so a discrete law (`Poisson`,
# `Binomial`, `BetaBinomial2`, ..., also under `truncated`) is one too. The
# families whose outcome structure is read from response values keep their
# refusal (`_SBValueStructuredFamily`).
_sb_observation_only_law(_callable, _rhs) = false
_sb_observation_only_law(
    ::Union{typeof(weighted),typeof(censored),typeof(interval_censored),
            typeof(primary_censored),typeof(double_interval_censored)}, _rhs) = true
_sb_observation_only_law(::Type{D}, _rhs) where {D<:Distribution} =
    D <: Distribution{<:Distributions.VariateForm,Distributions.Discrete} &&
    !(D <: _SBValueStructuredFamily)
function _sb_observation_only_law(::typeof(truncated), rhs)
    law = first(getargs(rhs))
    law isa ExprColumn && _sb_observation_only_law(getf(law), law)
end
function _sb_emit_prepared!(stmts, data, node::_BRMPreparedAssignment, key, source; kwargs...)
    _, rhs = getargs(source, 2)
    _sb_push_assignment!(stmts, data, key, rhs)
end
# An assignment is one SLIC statement. A model-scope `@scan` block
# (`_brm_parse_model_scan!`) is the statement of its first carried array: the
# block itself, in StanBlocks spelling, which binds every array it carries as
# a model-scope value of that name (stanblocks-use §35). Its further arrays
# are bound by that statement and add none of their own.
# A name for a true/false array stores numbers, and `_sb_stored_name` says what it is.
function _sb_push_assignment!(stmts, data, key, rhs)
    value = _sb_scalar_expr(rhs, data)
    push!(stmts, :($key = $(_sb_is_mask(_sb_flags(rhs)) ? _sb_mask_numbers(value) : value)))
end
function _sb_push_assignment!(stmts, data, key, rhs::ExprColumn{typeof(_brm_scan_block)})
    body = first(getargs(rhs))
    # It reads the model's values by name, as a cell without inputs does.
    scope = _SBCellScope(_brm_inline_scope(body), data, (), (), key, body)
    push!(stmts, _sb_cell_statement(_brm_model_scan_source(body), scope))
end
_sb_push_assignment!(stmts, data, key, ::ExprColumn{typeof(_brm_scan_carried)}) = stmts

_sb_emit!(stmts, data, key, op::ExprColumn; id_lookup=_sb_empty_id_lookup(), obs_n=nothing, cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(), group_block_lookup=Dict(), effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(), mod::Module=@__MODULE__) =
    _sb_emit_expr!(stmts, data, key, getf(op), op; id_lookup, obs_n, cv_groups, centered_groups, group_block_lookup, effect_overrides, r2d2, mod)
# Raw data / missing columns appear as top-level ops when the formula mentions
# them as bare references (e.g. `c2` in `loc ~ 1 + c2`). Nothing to emit — the
# prepass already stashed data columns in `data`.
_sb_emit!(stmts, data, key, ::DataColumn; kwargs...) = nothing
_sb_emit!(stmts, data, key, ::MissingColumn; kwargs...) = nothing
_sb_emit!(stmts, data, key, op; kwargs...) = error("sbimpl: top-level op for `$key` not an ExprColumn (got $(typeof(op)))")

_sb_emit_expr!(stmts, data, key, ::typeof(~), op; id_lookup=_sb_empty_id_lookup(), obs_n=nothing, cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(), group_block_lookup=Dict(), effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(), mod::Module=@__MODULE__) = begin
    # Hyper-predictor statements are not statements: the owning term's
    # emitter lowers them. Skipping here keeps them out of the sampling
    # path. B2 must ensure descriptor/post-passes account for skipped ops.
    isnothing(_hyper_predictor_statement(op)) || return nothing
    lhs, rhs = getargs(op, 2)
    _sb_sampling!(stmts, data, key, lhs, rhs; id_lookup, obs_n, cv_groups,
                  centered_groups, group_block_lookup, effect_overrides, r2d2, mod)
end
_sb_emit_expr!(stmts, data, key, ::typeof(assign), op; id_lookup=_sb_empty_id_lookup(), kwargs...) = begin
    _, rhs = getargs(op, 2)
    _sb_push_assignment!(stmts, data, key, rhs)
end
_sb_emit_expr!(stmts, data, key, f, op; kwargs...) = error("sbimpl: unsupported top-level op `$f` for `$key`")

_sb_empty_id_lookup() = Dict{Tuple{Symbol,Tuple{Symbol,Any}}, Any}()


# ---- sampling: likelihood vs linear-predictor split --------------------------

"""
    _sb_submodel_rhs!(stmts, data, target, f, rhs)

sbimpl extension hook. Override (e.g. in a downstream `-ext.jl`) to route
`target ~ f(...)` where `f` is a known SLIC submodel family
(a dose-response or time-course submodel, …) straight to `target ~ <slic>(; kwargs)`,
bypassing the population-linear-predictor wrap (which would otherwise
multiply the submodel output by a fresh β).

Return anything non-`nothing` to claim the binding; return `nothing` to
fall through to the default linear-predictor path. The default method
(this one) returns `nothing`.

**Use `import BayesianRegressionModels: _sb_submodel_rhs!`** (not
`using`) when adding methods from a downstream module so the binding is
extended rather than shadowed.

**Data keys and grouping columns.** A hook may store and read data under
any column's own name, including a column the same model uses as a ranef
grouping factor (the `g` in `(… | g)`, `(… | ID | g)`, or `gr(g, by=…)`),
in any formula order. BRM itself reads a grouping column only through the
dense integer index it derives (`g_idx`, level count `n_g`; `g__by__b_*`
for `gr(g, by=b)`), and drops the raw `g` from the Stan data only when no
emitted statement reads it (`_sb_settle_group_columns!`). A statement
that reads `g` while `data[g]` holds string labels is refused at build:
store an integer coding under `g`, or read `g_idx`. The derived index
names belong to BRM: if one already holds a different value when BRM
writes it, the build is refused (`_sb_set_group_index_datum!`).

**Replay.** [`reprocess`](@ref) calls the hook again on the replay
DataFrame and takes every data key it writes from that call, so a key the
hook derives from the term's columns (a schedule, an index, a count) is
re-derived for the new rows. Its vector columns come from the new
DataFrame; a scalar keyword column keeps the fitted value unless
`freeze_constants=false`. A value the hook computes from the data itself
is re-computed, so a calibration that must keep its fitted value is a
`name = constant(expr)` passed to the term as a keyword. On the replay
the hook must emit the statements it emitted for the fit.
"""
_sb_submodel_rhs!(stmts, data, target, f, rhs) = nothing

# A consumer term's data is computed inside its hook, where BRM records no
# transform it could re-run on new rows. A claimed call is recorded instead
# (`:submodel_hook`, under a key that is never Stan data), with the data keys
# the call wrote and the statements it emitted; `reprocess` re-invokes it
# (`_sb_reprocess_submodel_hook!`). BRM's own `kernel(...)` term records each
# key's provenance itself.
_sb_submodel_hook_key(target::Symbol) = Symbol(:__sb_submodel_hook__, target)
_sb_records_submodel_hook(_f) = true
_sb_records_submodel_hook(::typeof(kernel)) = false

# The record is read-only once made, so copies of a plan share it: its
# statements interpolate consumer objects (a `@slic` model holds its module),
# which `deepcopy` refuses.
struct _SBSubmodelHookCall
    f::Any
    target::Symbol
    rhs::Any
    keys::Tuple{Vararg{Symbol}}
    statements::Vector{Any}
end
Base.deepcopy_internal(x::_SBSubmodelHookCall, ::IdDict) = x

_sb_copy_statement(x::Expr) = copy(x)
_sb_copy_statement(x) = x

function _sb_claim_submodel!(stmts, data, target::Symbol, f, rhs)
    _sb_records_submodel_hook(f) || return _sb_submodel_rhs!(stmts, data, target, f, rhs)
    before = Dict{Symbol,Any}(data)
    first_statement = length(stmts) + 1
    claimed = _sb_submodel_rhs!(stmts, data, target, f, rhs)
    claimed === nothing && return nothing
    written = sort!(Symbol[k for (k, v) in data
                           if !haskey(before, k) || before[k] !== v])
    # The emitted statements belong to the model body; the record owns a copy.
    statements = Any[_sb_copy_statement(s) for s in stmts[first_statement:end]]
    _sb_record_preproc!(data, _sb_submodel_hook_key(target), PreprocEntry(
        :submodel_hook,
        _SBSubmodelHookCall(f, target, rhs, Tuple(written), statements),
        target, true))
    claimed
end

# ============================================================================
# do-block kernel surface (decision z9vkkf, User chose B): the consumer writes the
# per-subject cell body INLINE as a plate-style do-block, with the obs likelihood as
# ordinary `~` statements in the body (no `obs=` family DSL). Per-subject LPs own
# their random-effect blocks; the kernel only broadcasts the cell over their shared
# grouping.
#
# Multi-output (e.g. joint PK-PD, two correlated LP buckets). Give EACH output its
# OWN ragged observation column + time grid and observe it as a WHOLE column:
#
#   log_CL   ~ 1 + (1 | p | subject)
#   log_V    ~ 1 + (1 | p | subject)
#   log_Emax ~ 1 + (1 | q | subject)
#   log_EC50 ~ 1 + (1 | q | subject)
#   pred ~ kernel(
#       t_pk, t_pd, dose, dv_pk, dv_pd, log_CL, log_V, log_Emax, log_EC50,
#   ) do tpk, tpd, d, ypk, ypd, lCL, lV, lEmax, lEC50
#       conc = <PK prediction from lCL/lV over tpk>
#       resp = <PD prediction from lEmax/lEC50 (+ conc at tpd) over tpd>
#       ypk ~ normal(conc, sd)   # obs are just statements, one per output
#       ypd ~ normal(resp, sd)
#       conc                      # last expr = collected result
#   end
#
# Do-params bind to sliced positional data/LP args one-for-one, in order. Outer
# params (sd, covariates) are reached by lexical scope. No `by=`/`n_eta=`/
# `model=`/`obs=`.
#
# A custom `@deffun`-backed distribution must match one of its declared
# signatures exactly. For `truncated_normal`, a vector observation and location
# therefore require vector scale/bounds too; scalar captures must be lifted:
#
#   y ~ truncated_normal(mu,
#       rep_vector(sigma, dims(mu)[1]),
#       rep_vector(lloq, dims(mu)[1]),
#       rep_vector(uloq, dims(mu)[1]))
#
# Keep the `dims(mu)[1]` query inline: assigning it to an untyped plate-local
# name currently loses the integer type needed by `rep_vector`.
#
# NOT YET SUPPORTED — in-cell cmt/compartment masking. Keying ONE interleaved obs
# column by a cmt column INSIDE the cell —
#     y[c .== 1] ~ normal(conc[c .== 1], sd)   # <- does NOT transpile
# — is blocked in the StanBlocks substrate two ways: (1) a real ragged column slices
# to a native Stan `vector`, and `.==` on a native vector yields a real vector, not
# the `array[] int` mask boolean-mask indexing needs; (2) with an integer cmt column
# the mask + `findall` work, but the plate cannot hold the resulting `array[] int`
# index as a per-cell local ("scalar or vector[K] only (MVP)", StanBlocks
# `_plate_cell_shape`). Until that substrate lands, use separate per-output columns
# (above), or sub-select OUTSIDE the plate with a top-level integer index column over
# the collected result (`conc_pred[obs_idx] ~ ...`). This is NOT pending work: decision
# z9vkkf ("what @brm surface for cmt-keyed PK-PD obs?") was RESOLVED 2026-07-22 as
# "None of the above" — the ByCmt/obs-family extension, the defer, and the coupled
# `driver=` terms were ALL declined. So no cmt-keyed obs surface is being built; the
# per-output-column do-block form above is the answer.
#
# Walk a per-subject linear predictor to the groupings of its random effects —
# what lets `kernel(...)` DERIVE its plate grouping from the LPs handed in
# instead of being told via `by=` (v2, GO `0dnesv9`). `by=` only ever
# contributed the subject COUNT, restating a fact the ranef already knows, and
# was checked against nothing.
#
# Returns `(; key, column)` per distinct grouping in formula order — several
# `|ID|` blocks over one grouping are one grouping — or `nothing` for a
# per-subject LP without a random effect: it defines no grouping of its own and
# rides on the subject frame a ranef LP, or a no-random-effects panel's
# pre-grouped columns, define.
function _sb_kernel_lp_groupings(lp_col)
    decl = parent(lp_col)
    (decl isa ExprColumn && getf(decl) === ~) || error(
        "sbimpl: kernel(...) positional arg `$(name(lp_col))` is not a formula ",
        "statement; expected `$(name(lp_col)) ~ <terms>` in this @brm block.")
    rhs = getargs(decl)[2]
    _, ran_terms, _ = _sb_predictor_terms(rhs)
    isempty(ran_terms) && return nothing
    groupings = Any[]
    for rt in ran_terms
        desc = _sb_ranef_parts(rt)[3]
        # A multi-membership row belongs to several groups, so it never labels
        # a cell; it stays an ordinary term of the predictor.
        desc isa MultiMembershipTerm && continue
        key = _sb_group_key(desc)
        any(g -> isequal(g.key, key), groupings) && continue
        push!(groupings, (; key, column=desc isa NamedColumn ? desc : first(desc)))
    end
    isempty(groupings) && error(
        "sbimpl: kernel(...) per-subject linear predictor `$(name(lp_col))` has ",
        "only multi-membership random effects; a row of several groups cannot ",
        "label a plate cell. Add the `(1 | ID | subject)` term that names each ",
        "row's subject.")
    groupings
end

# The grouping of each of a kernel's per-subject LP positionals, `nothing` for
# an LP without a random effect or whose groupings label no row. Those LPs are
# checked against the subject count by `_brm_kernel_check_subject_frame_lp`
# once it is known; with no grouping at all the kernel is a no-random-effects
# panel.
#
# The plate's cells are the rows of the LPs' frame, one per subject. An LP
# whose random effects span several groupings — Kreise nested in Länder, `(1 |
# land | land_d) + (1 | kreis | ags_d)` — is labelled by the one whose column
# lists one unique label per row; the others are ordinary terms that already
# add to each row's predictor. Several such columns label the same rows in
# the same order: the labels of a `rows = groups(group => labels)` binding the
# cell reads name one, otherwise the first in the formula serves, except where
# the cell's `ragged(...)` inputs join its rows to cells by label. LPs that
# share no grouping keep their own, and the callers refuse the disagreement.
#
# An LP none of whose groupings lists one label per row — a size class over
# the cells, `log(cv) ~ 1 + (1 | class)` — labels no cell: each grouping is an
# ordinary random effect added into its row's value, as in brms, and the LP
# rides on the frame like one without a random effect (`nothing`), one row
# per cell.
function _sb_kernel_lp_buckets(lp_cols; ragged_cols=())
    per_lp = map(_sb_kernel_lp_groupings, lp_cols)
    candidates = map(per_lp) do groupings
        groupings === nothing && return nothing
        labelling = filter(g -> _brm_kernel_labels_rows(parent(parent(g.column))), groupings)
        isempty(labelling) ? nothing : labelling
    end
    grouped = filter(!isnothing, candidates)
    isempty(grouped) && return candidates
    shared = [g for g in first(grouped)
              if all(c -> any(h -> isequal(h.key, g.key), c), grouped)]
    if length(shared) > 1
        cells = Set(name(getargs(c)[3]) for c in ragged_cols if length(getargs(c)) == 3)
        named = filter(g -> name(g.column) in cells, shared)
        if length(named) == 1
            shared = named
        elseif !isempty(ragged_cols)
            error(
                "sbimpl: kernel(...) grouping columns ",
                join(("`$(name(g.column))`" for g in shared), ", "), " each list ",
                "one unique label per row, so each could label the plate's cells, ",
                "and its rows are joined to cells by label. Name the cell labels ",
                "in the binding the cell reads: `rows = groups(group => labels)`.")
        end
    end
    map(candidates) do c
        c === nothing && return nothing
        isempty(shared) ? first(c) : first(shared)
    end
end

# The cell already receives row i from EachRow. Substitute it inside the
# transpose that _sb_cell_value emits for M[i, :], so a row read alone
# needs no extra plate input to carry the index.
_sb_plate_row(x, source, param) = x
function _sb_plate_row(x::Expr, source, param)
    if Meta.isexpr(x, :ref, 3) && x.args[1] === source &&
            Meta.isexpr(x.args[2], :brm_plate_index) && x.args[3] === :(:)
        return param
    end
    Expr(x.head, map(a -> _sb_plate_row(a, source, param), x.args)...)
end

# Substitute a bare symbol inside a do-block cell body. `:kw` names and the
# field half of `a.b` are syntactic positions, never value references, so they
# are left alone; a `QuoteNode` is opaque. Dotted calls also use `:.`, but
# their second argument is a tuple of value expressions that must be visited.
_sb_subst_sym(x, from::Symbol, to) = x === from ? to : x
_sb_subst_sym(x::QuoteNode, ::Symbol, _to) = x
_sb_subst_sym(x::Expr, from::Symbol, to) =
    if x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        Expr(:., _sb_subst_sym(x.args[1], from, to), x.args[2])
    elseif x.head === :kw && length(x.args) == 2
        Expr(:kw, x.args[1], _sb_subst_sym(x.args[2], from, to))
    else
        Expr(x.head, (_sb_subst_sym(a, from, to) for a in x.args)...)
    end

# `_sb_subst_sym` over a model-scope statement, leaving a cell body that binds
# `from` (a parameter or a top-level assignment of its do-block) as it is: there
# `from` is the cell's own value.
_sb_subst_model_scope(x, from::Symbol, to) = _sb_subst_sym(x, from, to)
_sb_subst_model_scope(x::QuoteNode, ::Symbol, _to) = x
function _sb_subst_model_scope(x::Expr, from::Symbol, to)
    if x.head === :-> && length(x.args) == 2
        params = Meta.isexpr(x.args[1], :tuple) ? x.args[1].args : Any[x.args[1]]
        body = x.args[2]
        stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
        binds(s) = _sb_local_name(s) === from ||
            (Meta.isexpr(s, :(=), 2) || isxcall(s, :~)) && s.args[end-1] === from
        (from in params || any(binds, stmts)) && return x
    end
    x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
        return Expr(:., _sb_subst_model_scope(x.args[1], from, to), x.args[2])
    x.head === :kw && length(x.args) == 2 &&
        return Expr(:kw, x.args[1], _sb_subst_model_scope(x.args[2], from, to))
    Expr(x.head, (_sb_subst_model_scope(a, from, to) for a in x.args)...)
end

# `ragged(x, group)` does ONE thing, whatever `x` is: take a flat row axis and a
# key naming each of its rows' subject, and produce the ragged per-subject view.
# This helper computes that grouping — the row indices — and enforces the
# contract that makes it meaningful. Realizing the view is the caller's job,
# because a parameter and a data column can only be grouped in different places:
#
#   - a LINEAR PREDICTOR is a Stan parameter, so it cannot be grouped Julia-side
#     at all. The plate takes this index column and the cell fancy-indexes into
#     the (unsliced, event-length) predictor: `lp[rows]`.
#   - a RAW DATA column is Julia data, so it is simply gathered here into a
#     `Vector{Vector{T}}` and registered — StanBlocks ingests that as a ragged
#     column natively, exactly like a hand-prepared per-subject view.
#
# Same grouping either way; only the realization differs.
#
# `g_vals` is the kernel's per-subject label column IN ROW ORDER, because
# `_sb_kernel_doblock!` keeps cells in row order (see the ORDER note there).
# Cell `i` therefore gets the rows of the flat frame whose group label equals
# `g_vals[i]` — a LABEL join, not a level-index join, so it cannot silently
# disagree with the row-ordered linear predictors sharing the same plate.
# Nothing requires a subject's rows to be CONTIGUOUS, and nothing is reordered.
_sb_kernel_subject_values(raw, group::Symbol) =
    _brm_kernel_subject_values(raw, group; prefix="sbimpl")
_sb_kernel_ragged_partition(a_name, grp_name, ev_vals, subject_vals; observed::Bool=false) =
    _brm_kernel_ragged_partition(a_name, grp_name, ev_vals, subject_vals; prefix="sbimpl",
        observed)

# A plate's cells on a replayed frame: the labels of its cell column, one per
# row, or the distinct labels of its one grouping column.
function _sb_reprocess_kernel_cells(df, column, options; freeze=false)
    labels = options isa NamedTuple && get(options, :distinct_labels, false) ?
        _brm_kernel_distinct_labels(_brm_df_column(df, column), column;
            prefix="sbimpl: reprocess") :
        _sb_kernel_subject_values(_brm_df_column(df, column), column)
    if freeze && options isa NamedTuple && haskey(options, :fitted_cell_labels)
        fitted = options.fitted_cell_labels
        all(label -> label in fitted, labels) || throw(ArgumentError(
            "cell formula replay cannot introduce an unfitted cell; rebuild the model"))
        return copy(fitted)
    end
    labels
end

# A `:kernel_ragged` record's cells on a replayed frame: each cell's label
# (`subjects`), the event grouping column, each cell's rows of `df` (in the
# record's `order=` column when it has one) and that column's name.
function _sb_reprocess_kernel_rows(df, e::PreprocEntry, freeze::Bool)
    arg_name, event_group, subject_group = e.raw_ref
    subjects = _sb_reprocess_kernel_cells(df, subject_group, e.const_; freeze)
    event_groups = _brm_df_column(df, event_group)
    event_groups isa AbstractVector || error(
        "sbimpl: reprocess: kernel event grouping column `$event_group` " *
        "must be a vector, got $(typeof(event_groups))")
    rows = _sb_kernel_ragged_partition(
        arg_name, event_group,
        collect(_brm_group_values(event_groups)), subjects;
        observed=get(e.const_, :observed, false))
    order = get(e.const_, :order, nothing)
    isnothing(order) || _brm_kernel_order_rows!(rows, _brm_df_column(df, order),
        order, event_group, length(event_groups); prefix="sbimpl: reprocess")
    (; subjects, event_groups, rows, order)
end

# The data sources of the series an observed scan reads in a plate cell: an
# `AR1Normal` response, or the series of a cell's own `@scan`.
function _sb_scan_series_sources(sb::SBBRMI)
    plan = _generative_plan(sb, nothing, Set{Symbol}())
    Set{Symbol}(d.data_source for d in plan.declarations
        if d.role === :observation && d.family in (:AR1Normal, :scan) &&
           !isnothing(d.data_source))
end

# A replay's series an observed scan reads may hold `missing` responses
# (StanBlocks 0.2.70): the observed entries keep their densities, and each
# `missing` entry after a series' last observed one is drawn from its step,
# continuing from the last observed value. A column with no values at all is
# replayed as absent, so its series start from the law of a new run, as
# without the column. A `missing` entry before a series' last observed entry is
# refused (`_sb_check_series_gaps`). Returns the replay data and the raw columns
# that hold some `missing` entries: the program reads them only through their
# gathered series, so `reprocess` leaves the raw column out of its data.
function _sb_series_replay_data(sb::SBBRMI, df, freeze::Bool)
    series = nothing
    valueless = Symbol[]
    partial = Set{Symbol}()
    for (key, e) in sb.preproc
        e.kind === :kernel_ragged && !e.const_.is_lp || continue
        column = first(e.raw_ref)
        _brm_df_has_column(df, column) || continue
        values = _brm_df_column(df, column)
        values isa AbstractVector && any(ismissing, values) || continue
        isnothing(series) && (series = _sb_scan_series_sources(sb))
        key in series || continue
        if all(ismissing, values)
            push!(valueless, column)
        else
            _sb_check_series_gaps(df, e, values, freeze)
            push!(partial, column)
        end
    end
    isempty(valueless) && return df, partial
    _BRMReplayData(df, Dict{Symbol,Any}(column => _BRMReplayFailure(
        "sbimpl: reprocess: replay column `$column` holds no values, so its series " *
        "are forecast as without the column") for column in valueless)), partial
end

# A `missing` entry before a series' last observed entry would be a parameter
# of the replay that the fit does not have, so the fit's draws could not be
# replayed; given the later observation, its law is also an interpolation, not
# a forecast. A step that was not recorded is left out of the rows instead.
function _sb_check_series_gaps(df, e::PreprocEntry, values, freeze::Bool)
    (; subjects, rows, order) = _sb_reprocess_kernel_rows(df, e, freeze)
    times = isnothing(order) ? nothing : _brm_df_column(df, order)
    place(row) = isnothing(times) ? "row $row" :
        "row $row (`$order` = $(repr(times[row])))"
    for (label, cell) in zip(subjects, rows)
        last_observed = findlast(row -> !ismissing(values[row]), cell)
        isnothing(last_observed) && continue
        gap = findfirst(row -> ismissing(values[row]), view(cell, 1:last_observed))
        isnothing(gap) && continue
        error("sbimpl: reprocess: series $(repr(label)) of `$(first(e.raw_ref))` is ",
            "`missing` at ", place(cell[gap]), " but observed later, at ",
            place(cell[last_observed]), ". A replay forecasts the `missing` entries ",
            "after a series' last observed entry, continuing from it. An earlier ",
            "`missing` entry would be a parameter the fit does not have, and given the ",
            "later observation its law is an interpolation, not a forecast. Leave a ",
            "step that was not recorded out of the rows.")
    end
end

function _sb_kernel_ragged_rows(data, arg_col, grp_arg, g_vals;
                                allow_unbound_observation=false, order=nothing,
                                observed::Bool=false)
    prepared = _brm_kernel_ragged_rows(arg_col, grp_arg, g_vals;
        prefix="sbimpl", allow_unbound_observation, order, observed,
        output_reads=get(data, _SB_KERNEL_OUTPUT_READS_KEY, ()))
    # Non-numeric labels only join rows in preparation; Stan consumes indices.
    all(v -> v isa Real, prepared.group_values) || pop!(data, prepared.group_name, nothing)
    (prepared.rows, prepared.is_lp, prepared.is_unbound)
end

# Is a kernel cell parameter OBSERVED by the cell body — the LHS of a top-level
# in-cell `~` statement? The do-block body is captured verbatim (macro.jl `_x`),
# so observation statements keep their surface `yy ~ family(...)` call form.
# Top-level statements and the seeds and steps of the cell's `@scan` blocks
# count (`y[t] ~ …` observes an entry of the cell's `y`); any other nested
# observation is outside the omission surface (it keeps the loud missing-column
# error below).
function _sb_cell_param_observed(body_stmts, param::Symbol)
    for s in _brm_plate_flat_statements(body_stmts)
        s isa Expr || continue
        s.head === :call && length(s.args) >= 3 && s.args[1] === :~ || continue
        lhs = s.args[2]
        name = lhs isa Symbol ? lhs : _sb_plan_lhs_name(lhs)
        name === param && return true
    end
    false
end

# Split a kernel do-block lambda into its plain-name params and body statements;
# `nothing` when the lambda is malformed. The emitter validates loudly on
# `nothing`; formula walkers (which run where emission already succeeded) skip.
function _sb_kernel_lambda_parts(lam; component_field=_brm_component_field_expr)
    scope = _brm_inline_scope(lam)
    lam = _brm_inline_expr(lam)
    lam isa Expr && lam.head === :-> && length(lam.args) >= 2 || return nothing
    ptuple = lam.args[1]
    params = ptuple isa Symbol ? Symbol[ptuple] :
        (Meta.isexpr(ptuple, :tuple) && all(p -> p isa Symbol, ptuple.args) ?
            Symbol[ptuple.args...] : nothing)
    isnothing(params) && return nothing
    body = lam.args[2]
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    final = findlast(statement -> !(statement isa LineNumberNode), statements)
    if final !== nothing && Meta.isexpr(statements[final], :return) &&
            length(statements[final].args) == 1
        # Both backends collect the terminal value. Keep the caller's captured
        # body intact and pass the value expression to the plate/source emitter.
        statements = copy(statements)
        statements[final] = only(statements[final].args)
    end
    # A cell's reads of a named-return component's fields, for both backends.
    (params, _brm_cell_component_reads(statements, scope, component_field))
end

# The column a kernel positional binds to its cell formal: the column itself,
# or the flat column of a `ragged(y, group[, cells])` positional; `nothing`
# otherwise.
_sb_kernel_positional_column(c::NamedColumn) = c
_sb_kernel_positional_column(c::ExprColumn{typeof(ragged)}) =
    length(getargs(c)) in (2, 3) ? first(getargs(c)) : nothing
_sb_kernel_positional_column(_) = nothing

# Indexes (1-based into `positionals`, i.e. `dcols[2:end]`) of omitted kernel
# OUTCOMES: `MissingColumn`-backed positionals whose cell parameter is observed
# in-cell. The omitted response column is the one prior spelling, so these
# positionals drop out of the plate (count form) and their in-cell `~`
# forward-simulates per cell. A `MissingColumn` positional that is never
# observed is an input problem and stays a loud error at the call site.
# Shared by the emitter (which drops the positions) and the plan collector
# (which marks the unconditioned in-cell `~` an observation); both read the same
# formula body, so the classification cannot disagree with emission.
function _sb_kernel_unbound_cell_idx(positionals, params::Vector{Symbol}, body_stmts)
    found = Int[]
    length(params) == length(positionals) || return found
    for (i, c) in enumerate(positionals)
        response = _sb_kernel_positional_column(c)
        response isa NamedColumn && parent(response) isa MissingColumn || continue
        _sb_cell_param_observed(body_stmts, params[i]) || continue
        push!(found, i)
    end
    found
end

function _sb_declares_link(arg, link)
    decl = _named_op(arg)
    isnothing(decl) && return false
    getf(decl) === (~) || return false
    lhs, _ = getargs(decl, 2)
    lhs isa ExprColumn && _peel_lp_lhs(lhs) === (link, name(arg))
end

# A `kernel(...)` positional (or `ragged(...)` first arg) guessing the LINK
# spelling of a linked linear predictor — `log(Vc)` after `log(Vc) ~ ...`.
# The classifier below only accepts bare `NamedColumn`s, so that guess fails
# with a bare-type error; detect it here and redirect to the working spelling
# instead (snag `linked-lp-kernel-66e54eca`). Returns `(inner_name, link_fn)`
# on a match, `nothing` otherwise. Fail-closed: the inner name must resolve to
# a `~` declaration whose LHS link is the SAME function — a `sqrt(Vc)` guess
# against a `log(Vc)` declaration, or any call over a data column, keeps the
# generic error.
function _sb_kernel_link_match(c)
    c isa ExprColumn || return nothing
    f = getf(c)
    f === ragged && return nothing
    args = getargs(c)
    length(args) == 1 || return nothing
    inner = only(args)
    _sb_declares_link(inner, f) || return nothing
    (name(inner), f)
end

# Redirect sentence for the classifier errors below; empty when `c` is not a
# link-spelling guess. The bare public name is bound on the RESPONSE scale
# (`Vc = exp(log_Vc)`), so the cell must use it directly, not re-apply the
# inverse link.
function _sb_kernel_link_advice(c)::String
    found = _sb_kernel_link_match(c)
    isnothing(found) && return ""
    inner_name, f = found
    inv = try
        _sb_link_call(InverseFunctions.inverse(f), _brm_lp_emitted_name(inner_name, f))
    catch
        nothing
    end
    binding = isnothing(inv) ? "the response scale" :
        "the response scale (`$inner_name = $inv`)"
    " If `$inner_name` is the linked predictor declared by `$f($inner_name) ~ ...`, " *
        "pass the bare name `$inner_name` instead — the plate slices it on " *
        "$binding, so drop the inverse-link call from the cell."
end

function _sb_kernel_doblock!(stmts, data, target::Symbol, dcols, kw)
    haskey(kw, :by) && error(
        "sbimpl: kernel(...) do-block form no longer accepts `by=`; grouping is ",
        "derived from its per-subject linear-predictor positional args.")
    haskey(kw, :n_eta) && error(
        "sbimpl: kernel(...) do-block form no longer accepts `n_eta=`; declare ",
        "per-subject linear predictors with `(1 | ID | group)` terms and pass ",
        "those LPs positionally.")
    haskey(kw, :model) &&
        error("sbimpl: kernel(...) do-block form takes an inline do-block, not `model=`")
    haskey(kw, :obs) &&
        error("sbimpl: kernel(...) do-block form takes ordinary `~` statements, not `obs=`")

    lam = _brm_julia_body(first(dcols))
    parts = _sb_kernel_lambda_parts(lam; component_field=_sb_component_field_expr)
    isnothing(parts) &&
        error("sbimpl: kernel(...) do-block params must be plain names (no types/defaults)")
    params, body_stmts = parts
    # A simplex latent whose concentration the model samples takes the stick
    # frame (cell_total_coordinates.jl).
    stick_cells = get(data, _SB_STICK_CELLS_KEY, nothing)
    stick_cells === nothing || (body_stmts = _brm_mark_stick_cell_latents(body_stmts,
        get(stick_cells, target, Set{Symbol}())))

    # positional args (everything after the do-block); sliced in the plate.
    # Three admissible kinds:
    #
    #   - a RAW DATA column   -> register its vector in `data`;
    #   - a LATENT per-subject LINEAR PREDICTOR declared by an earlier formula
    #     statement (`log_CL ~ 1 + weight + (1|p|subject)`) -> emit NOTHING here.
    #     `_sb_linear_predictor!` has already assigned that name in the SLIC body,
    #     so the plate can slice it by name. Registering it as data would shadow
    #     the parameter with a constant (v2, decision `0dnesv9`).
    #     Such an LP needs no reshaping: the kernel contract is one row per
    #     subject, so an ordinary LP over that frame is ALREADY length n_subjects.
    #   - `ragged(x, group)` -> a SECONDARY row axis: `x` lives on some other frame
    #     (one row per dose event / op), `group` names the subject of each of its
    #     rows. The first two kinds are both length n_subjects and slice to a
    #     SCALAR per cell; this one slices to a ragged VECTOR. `x` may be a linear
    #     predictor OR a raw flat data column — it is the same grouping either
    #     way, and only the realization differs (see `_sb_kernel_ragged_rows`):
    #     a predictor is a parameter, so the plate takes an index column and the
    #     cell parameter is rewritten to `x[<those rows>]`; a data column is
    #     gathered Julia-side into a ragged column and registered under a derived
    #     name, leaving the flat original in place for any term that still needs it.
    # Omitted outcomes (the one prior spelling for kernel responses): these
    # positionals drop out of the plate below, leaving a count-form plate over
    # the known subject count whose in-cell `~` forward-simulates per cell.
    # Indexes stay aligned with `dcols[2:end]` until after the `ragged(...)`
    # substitutions, which address `slice_params` positionally.
    unbound_idx = Set(_sb_kernel_unbound_cell_idx(dcols[2:end], params, body_stmts))
    first_axis = _brm_kernel_first_axis(lam, dcols[2:end]) ? name(dcols[2]) : nothing
    dcol_names    = Symbol[]
    lp_cols       = Any[]
    read_outputs  = Symbol[]
    value_inputs = Symbol[]
    ragged_specs  = Any[]
    ragged_cols   = Any[]
    for (i, c) in enumerate(dcols[2:end])
        if c isa ExprColumn && getf(c) === ragged
            arg_col, grp_arg = _brm_kernel_ragged_args(c; prefix="sbimpl")
            push!(ragged_cols, c)
            arg_col isa NamedColumn || error(
                "sbimpl: kernel(...) `ragged(...)`: the first argument must name a ",
                "linear predictor declared in this @brm block, or a raw data column; ",
                "got a bare $(typeof(arg_col)).",
                _sb_kernel_link_advice(arg_col))
            gath_sym = Symbol("kernel_", target, "_", name(arg_col), "_ragged")
            # A vector read through a second grouping is a second gather
            # (`x[rows[i]]` beside `x[other[i]]`), named after its cell name.
            gath_sym in dcol_names && i <= length(params) &&
                (gath_sym = Symbol("kernel_", target, "_", params[i], "_ragged"))
            gath_sym in dcol_names && (gath_sym = Symbol("kernel_", target, "_", name(arg_col), "_", i, "_ragged"))
            (; into, order, matrix_rows) = _brm_kernel_ragged_options(c; prefix="sbimpl")
            push!(ragged_specs, (i, arg_col, grp_arg, gath_sym, into, order, matrix_rows))
            push!(dcol_names, gath_sym)
            continue
        end
        c isa NamedColumn || error(
            "sbimpl: kernel(...) positional args (after the do-block) must be a data ",
            "column, a per-subject linear predictor declared in this @brm block, or ",
            "a secondary-axis predictor/column wrapped as `ragged(x, group)`; got a ",
            "bare $(typeof(c)).",
            _sb_kernel_link_advice(c))
        k = name(c)
        if parent(c) isa DataColumn
            v = parent(parent(c))
            data[k] = v
        elseif k === first_axis || _brm_kernel_value_input(c)
            # Read assignments, components and producer plates on their own
            # result axes, without inferring rows from their shared inputs.
            push!(value_inputs, k)
        elseif parent(c) isa MissingColumn && k in get(data, _SB_KERNEL_OUTPUT_READS_KEY, ())
            # Another cell's non-collected indexed output, emitted before this
            # cell (`_brm_prepare_program`): sliced by name like a collected
            # output that carries no grouping of its own.
            push!(read_outputs, k)
        elseif parent(c) isa MissingColumn
            # Unbound kernel positional: no data to bind and no LP bucket to
            # walk. An omitted OUTCOME (observed in-cell) drops out of the
            # plate below — its cell parameter becomes a fresh per-cell `~`
            # that forward-simulates; anything else is an input whose column
            # is missing or misnamed (or an outcome observed only in a nested
            # position the top-level scan cannot see), which stays loud.
            i in unbound_idx || error(
                "sbimpl: kernel(...) positional arg `$k` has no data column. " *
                "If it is an input, the column is missing or misnamed; if it " *
                "is an outcome, omitting it for prior draws requires a " *
                "top-level in-cell `~` observation statement over its cell " *
                "parameter.")
        else
            push!(lp_cols, c)
        end
        push!(dcol_names, k)
    end
    ndata = length(dcol_names)

    length(params) == ndata || error(
        "sbimpl: kernel(...) do-block has $(length(params)) params but expects ",
        "$ndata — exactly one per positional data/LP arg.")
    slice_params = copy(params)
    # Omitted outcomes leave the plate (count form); everything else stays.
    # `dcol_names` never changes again, so its kept slice is final here, while
    # `slice_params` is sliced after the `ragged(...)` substitutions below.
    kept = [j for j in eachindex(dcol_names) if j ∉ unbound_idx]
    kept_names = dcol_names[kept]
    cell_count(k) = k === first_axis ? size(data[k], 1) : length(data[k])

    # n_subjects + long-format guard (pre-grouped: one row per subject).
    #
    # v2 (`0xuaz0k`) derives the subject grouping from the per-subject LPs' ranef
    # bucket — `by=` only ever restated a fact the ranef already knew (the subject
    # count). That premise fails for a genuine NO-random-effects panel (Charles
    # Driver's ctsem fit sets `indvarying = FALSE`: many subjects, ALL parameters
    # shared), which carries no ranef bucket to derive from. Snag
    # `a-hierarchical-b-78a26fe9`: such a panel passes its data PRE-GROUPED — one
    # entry per subject in every positional column, exactly as the pre-ragged
    # `Vector{Vector}` columns already are — so the only fact the ranef path ever
    # contributed here, the subject COUNT, is the columns' common length. There is
    # no group column, so `ragged(...)` (which joins a secondary event axis onto
    # subject LABELS) has nothing to join against and is rejected in this mode.
    nsub_sym = Symbol("kernel_nsub_", target)
    # Only an LP with a random effect whose grouping lists one label per row
    # names the subjects. Any other rides on the subject frame the others, the
    # cell labels, or the pre-grouped columns define.
    lp_buckets = _sb_kernel_lp_buckets(lp_cols; ragged_cols)
    grouped = [b for b in lp_buckets if b !== nothing]
    # Cells that are the distinct labels of the plate's one grouping column
    # (`_brm_kernel_plate_cells`), which replay recounts the same way.
    distinct = false
    if isempty(grouped) && !isempty(ragged_specs)
        # Label-anchored plate: no per-cell LP carries a ranef bucket, so the
        # cells are the rows of the explicit cell label column every
        # `ragged(x, group => cells)` names — districts beside their totals,
        # with each facility row joining its district by label — or, for a
        # `groups(g)` plate, the labels of `g`. Replayed on a new frame this is
        # the ordinary subject-labelled plate below.
        lp_names = Set(name(c) for c in lp_cols)
        ragged_names = Set(spec[4] for spec in ragged_specs)
        cells = _brm_kernel_plate_cells(ragged_cols; prefix="sbimpl")
        group_col, g_vals, distinct = cells.column, cells.values, cells.distinct
        nsub = length(g_vals)
        for k in kept_names
            (k in lp_names || k in ragged_names || !haskey(data, k)) && continue
            cell_count(k) == nsub || error(
                "sbimpl: kernel(...) per-cell column `$k` has ",
                "$(cell_count(k)) entries for the $nsub cells of `",
                "$(name(group_col))`; a per-cell data column belongs to the ",
                "cell label column's frame, one entry per cell row.")
        end
        all(v -> v isa Real, g_vals) || pop!(data, name(group_col), nothing)
        data[nsub_sym] = nsub
        _sb_record_preproc!(data, nsub_sym, PreprocEntry(:kernel_subject_count,
            distinct ? (; distinct_labels=true) : nothing, name(group_col), false))
    elseif isempty(grouped)
        # The subject count is the common length of the pre-grouped data
        # columns or, when the cell slices only LPs (beside omitted outcomes),
        # of the per-subject columns those LPs read.
        lp_names = union(Set(name(c) for c in lp_cols), read_outputs, value_inputs)
        counted = [(k, cell_count(k)) for k in kept_names if k ∉ lp_names]
        isempty(counted) &&
            foreach(c -> append!(counted, _brm_kernel_lp_data_lengths(c)), lp_cols)
        isempty(counted) && isempty(value_inputs) && error(
            "sbimpl: kernel(...) with no random-effect linear predictor needs at least ",
            "one pre-grouped per-subject data column to derive the subject count from; ",
            "omitted outcomes cannot supply it.")
        col_lens = unique(last.(counted))
        length(col_lens) <= 1 || error(
            "sbimpl: kernel(...) pre-grouped per-subject columns disagree on the ",
            "subject count: ",
            join(("$(k)=$(n)" for (k, n) in counted), ", "),
            ". Every positional column must carry exactly one entry per subject.")
        nsub = isempty(col_lens) ? nothing : only(col_lens)
        # Count only; no group column exists (labels are the implicit 1:nsub row
        # order). Replayed on a new frame, the count is the length of the first
        # of these columns that frame carries — see the `:kernel_subject_count`
        # reprocess branch. A forecast replay's frame lacks the response.
        if nsub === nothing || first_axis in value_inputs
            # A derived array can own the plate's extent. Take that axis
            # from the emitted value even when the cell also slices data.
            nsub_sym = nothing
        else
            data[nsub_sym] = nsub
        end
        vector_names = Set(name(c) for c in lp_cols if !isnothing(_brm_parameter_length(c)))
        columns = Tuple(k for (k, _) in counted if k ∉ vector_names)
        if nsub_sym === nothing
            nothing # The emitted value, not preparation data, owns the extent.
        elseif isempty(columns)
            # Sampled vectors supply a fitted axis, never a raw-data column.
            _sb_record_static!(data, nsub_sym)
        else
            options = (; from_data_length=true, columns)
            first_axis in columns && (options = merge(options, (; first_axis)))
            _sb_record_preproc!(data, nsub_sym, PreprocEntry(
                :kernel_subject_count, options, first(columns), false))
        end
    else
        # ORDER: cells stay in ROW order, deliberately. `_sb_linear_predictor!`
        # returns `popefs(X) + rows_dot_product(Z, b[group_idx,:])`, i.e. a
        # ROW-ordered vector of length n_rows — it has already mapped level -> row.
        # Reordering cells to the ranef's LEVEL order (which `_brm_level_index` sorts)
        # would therefore MIS-align the LP against its own subjects whenever the
        # labels are not sorted. The only thing that must hold is the bijection
        # below: one level per row.
        groups = unique([b.key for b in grouped])
        length(groups) == 1 || error(
            "sbimpl: kernel(...) per-subject linear predictors disagree on their ",
            "grouping — got groups $(groups) across $(Tuple(name(c) for c in lp_cols)). ",
            "LPs may use distinct `|ID|` buckets, but every LP handed to one kernel ",
            "must describe the same subjects.")
        group_col = first(grouped).column
        _brm_kernel_check_cell_labels(ragged_cols, name(group_col); prefix="sbimpl")

        # The labels identify groups to Julia callers but never enter the emitted
        # Stan program: only their count and row order do. Accept arbitrary unique
        # labels so a reusable generative-plan builder can rebuild on genuinely new
        # subject ids without app-local recoding to 1:n.
        g_vals = _sb_kernel_subject_values(
            parent(parent(group_col)), name(group_col))
        nsub = length(g_vals)
        # Arbitrary labels identify rows on the Julia side; the emitted Stan program
        # consumes only their integer index/count. The generic data prepass has
        # already materialised the raw column, so discard it when Stan cannot type it
        # (e.g. `Vector{String}`). Numeric group labels remain available in case the
        # consumer also passed that column to the cell as ordinary numeric data.
        all(v -> v isa Real, g_vals) || pop!(data, name(group_col), nothing)
        data[nsub_sym] = nsub
        _sb_record_preproc!(data, nsub_sym,
            PreprocEntry(:kernel_subject_count, nothing, name(group_col), false))
    end
    for (c, b) in zip(lp_cols, lp_buckets)
        b === nothing && _brm_kernel_check_subject_frame_lp(c, nsub; prefix="sbimpl")
    end

    # `ragged(x, group)` positionals, now that the subject row order is known.
    #
    # A PREDICTOR cannot be grouped Julia-side, so the plate takes a per-subject
    # INDEX column in the arg's place and the cell parameter the consumer wrote is
    # rewritten to the fancy-index `x[<rows>]` wherever it appears in the body —
    # `exp(lF)` then reads the secondary-axis parameter directly instead of a
    # redundant per-cell copy of it.
    #
    # A DATA column is just gathered here, and registered under the DERIVED name
    # rather than its own. Wrapping it for the cell must not claim the flat
    # column: something else may name it on its own axis — `hsgp(log_dose)` over
    # the event frame, say — and that term registers it through its own path.
    #
    # A response the cell observes through its grouping must have every entry
    # in a cell (`_brm_kernel_unobserved_entries`); its record says so, so a
    # replay checks the new rows the same way.
    observed_idx = Set(spec[1] for spec in ragged_specs
        if _sb_cell_param_observed(body_stmts, params[spec[1]]))
    for (i, arg_col, grp_arg, gath_sym, into, order, matrix_rows) in ragged_specs
        rows, is_lp, is_unbound = _sb_kernel_ragged_rows(data, arg_col, grp_arg, g_vals;
            allow_unbound_observation=i in unbound_idx, order, observed=i in observed_idx)
        # An `into=` index column gathers its rebased positions, not its raw
        # row numbers; the target's labels only join rows here.
        flat = isnothing(into) ? nothing :
            _brm_kernel_ragged_index_values(arg_col, grp_arg, into; prefix="sbimpl")
        isnothing(into) || all(v -> v isa Real, parent(parent(into))) ||
            pop!(data, name(into), nothing)
        # The grouping column fixes the omitted response's per-cell row axis,
        # but it supplies no observed values. Keep the response out of data and
        # out of the plate's sliced positionals so the in-cell `~` simulates it.
        is_unbound && continue
        if is_lp
            data[gath_sym] = rows
            rows_param = Symbol("kernel_rows_", params[i])
            slice_params[i] = rows_param
            # Whole rows of a matrix value (`G[p, :]`) read as `G[rows, :]`.
            sliced = matrix_rows ? :($(name(arg_col))[$rows_param, :]) :
                :($(name(arg_col))[$rows_param])
            body_stmts = Any[_sb_subst_sym(s, params[i], sliced) for s in body_stmts]
        else
            isnothing(flat) && (flat = parent(parent(arg_col)))
            # Whole rows of a data matrix: one matrix per cell.
            data[gath_sym] = matrix_rows ? [flat[r, :] for r in rows] :
                _brm_gather_cells(flat, rows)
        end
        options = (; is_lp)
        matrix_rows && (options = merge(options, (; matrix_rows=true)))
        isnothing(into) || (options = merge(options, (; into=name(into))))
        isnothing(order) || (options = merge(options, (; order=name(order))))
        distinct && (options = merge(options, (; distinct_labels=true)))
        i in observed_idx && (options = merge(options, (; observed=true)))
        _sb_record_preproc!(data, gath_sym, PreprocEntry(:kernel_ragged, options,
            (name(arg_col), name(grp_arg), name(group_col)), false))
    end

    # Per-subject plate: slice params bind the data columns and already-emitted LPs;
    # the user's inline body (obs `~` statements and all) runs inside; its last
    # expression is collected. An observation-only cell ends in `nothing`, so
    # the plate collects no result: StanBlocks declares no `target` and keeps the
    # cell locals as `<target>_<local>`. Omitted outcomes are already gone from both lists,
    # so the plate is count-form over `outer` for them while bound positionals
    # keep slicing; the dropped cell parameter becomes a fresh per-cell `~`.
    kept_params = slice_params[kept]
    _sb_check_cell_family_by_codes(body_stmts, data, kept_names, kept_params,
        _brm_inline_scope(lam); kernel=target)
    body_stmts = _sb_cell_formulas!(body_stmts, data, target, kept_names, kept_params,
        _brm_inline_scope(lam);
        labels=isempty(grouped) && isempty(ragged_specs) ? (nsub === nothing ? () : 1:nsub) : g_vals,
        group=isempty(grouped) && isempty(ragged_specs) ? nothing : name(group_col), distinct)
    _brm_check_cell_total_latents(body_stmts, params, _brm_inline_scope(lam); prefix="sbimpl")
    body_stmts = _sb_cell_prior_order(body_stmts, kept_params)
    for column in dcols[2:end]
        if column isa NamedColumn && parent(column) isa DataColumn &&
                parent(parent(column)) isa _BRMCollectionAxis
            body_stmts = _sb_collection_cell!(body_stmts, data, parent(parent(column)),
                kept_names, kept_params, _brm_inline_scope(lam))
            break
        end
    end
    # The cell is Julia source; give StanBlocks its Stan spellings.
    body_stmts = _sb_cell_statements(_sb_cell_ar1_normal_calls(body_stmts, kept_params),
        _SBCellScope(_brm_inline_scope(lam), data, kept_names, kept_params, target, first(dcols)))
    plate_body = Expr(:block, body_stmts...)
    # A producer's collected or indexed side output holds whole cells.
    # In particular, fixed-width vectors are stored as matrix columns, so
    # ordinary positional matrix slicing would select channels instead.
    # `kept_names` is authoritative here: `_sb_cell_formulas!` has added each
    # formula cell's prepared inputs and removed the positionals it consumed,
    # so an output is recognised by its name, not by its authored position.
    outputs = Set(dcol_names[j] for j in kept if _sb_plate_output(dcols[j + 1], data))
    # `B[i]` of a matrix is no row in Julia (`_brm_check_matrix_slices`). StanBlocks' types
    # show one that a component is given, or a default or cell local computes.
    entries = lam isa _BRMInlineBody && !isnothing(lam.plate) && isnothing(lam.plate.header)
    plate_inputs = Any[input in outputs ? Expr(:call, brm_plate_cells, input) :
        input === first_axis ? Expr(:call, brm_plate_axis, input) :
        entries && !haskey(data, input) ? Expr(:call, brm_plate_entries, input) : input
        for input in kept_names]
    if first_axis !== nothing
        # A direct M[i] reads the first entry of row i. Rewrite it before
        # binding M[i, :] to the entire row, so the two reads stay distinct.
        param = first(params)
        plate_body = _sb_subst_sym(plate_body, param, Expr(:call, brm_plate_axis_entry, param))
        plate_body = _sb_plate_row(plate_body, first_axis, param)
    end
    if _brm_plate_has_index(plate_body)
        occupied = _rk_source_symbols!(Set{Symbol}(keys(data)), plate_body)
        union!(occupied, kept_params)
        index = _rk_ast_fresh_name("brm_cell_index", occupied)
        count = nsub_sym === nothing ? Expr(:call, :length, first(plate_inputs)) : nsub_sym
        push!(plate_inputs, Expr(:call, :linspaced_int_array, count, 1, count))
        push!(kept_params, index)
        plate_body = _brm_plate_bind_index(plate_body, index)
    end
    plate_call = nsub_sym === nothing ? Expr(:call, :plate, plate_inputs...) :
        Expr(:call, :plate,
            Expr(:parameters, Expr(:kw, :outer, Expr(:tuple, nsub_sym))),
            plate_inputs...)
    if isempty(plate_inputs) && nsub_sym !== nothing
        # A count-only plate binds its index even when the member's priors
        # have no data arguments and the body never reads that index.
        occupied = _rk_source_symbols!(Set{Symbol}(keys(data)), plate_body)
        push!(kept_params, _rk_ast_fresh_name("brm_cell_index", occupied))
    end
    plate_do = Expr(:do, plate_call,
        Expr(:->, Expr(:tuple, kept_params...), plate_body))
    push!(stmts, :($target ~ $plate_do))
    :done
end

function _sb_submodel_rhs!(stmts, data, target::Symbol, ::typeof(kernel), rhs)
    dcols = getargs(rhs)
    kw = getkwargs(rhs)
    # do-block form (decision z9vkkf, User chose B):
    # `kernel(datacols..., per_subject_lps...) do slices..., lps... <body> end`.
    # @brm captures the do-block as a verbatim lambda first-arg (macro.jl `_x`);
    # dispatch to the inline-body emitter.
    if !isempty(dcols) && _sb_kernel_lambda_parts(first(dcols)) !== nothing
        return _sb_kernel_doblock!(stmts, data, target, dcols, kw)
    end
    error(
        "sbimpl: kernel(...) only accepts the inline do-block form; the legacy ",
        "`model=`/`obs=` surface was removed. Declare per-subject linear predictors, ",
        "pass them positionally, and write observation `~` statements in the cell.")
end

# ---- structured-latent (group-block) declaration + emit API -----------------
#
# This is BRM's GENERAL structured-latent floor (KB todo ez6anl; user resolved
# `1o7se36` to build the general mechanism, not a one-off). A term author
# declares one-or-more STRUCTURED latent fields — matrix-valued per-group blocks,
# each with its OWN prior (correlated-normal, iid-normal, or an element-wise
# possibly-clamped / non-normal distribution) — by defining a
# `_sb_term_group_block` method. Prepass 2.5 reads the declaration, allocates one
# block per field, and threads the un-expanded n_groups×K matrices into the term
# at emit time via `_sb_emit_group_block_term!`. Basis evaluation stays in-term.
#
# Three consumers shape this API: hsgp(x, by=g) (per-group iid-normal HSGP weights,
# the deliverable), obs_scale (matrix<lower=0> element-wise Exponential, decision
# 10uz10q — proven via `sb_group_clamped_demo`, not yet wired), and future
# splines-by-group (per-group normal spline coefficients).
#
# Declaration shape — the 2-arg `_sb_term_group_block(f, call)` form receives the
# term CALL so a term can declare fields conditional on its actual arguments
# (hsgp only declares a block when called with `by=`). It returns EITHER:
#   (a) legacy single correlated-normal block:
#       (; n_per_group::Int, group_arg_pos|group_fn, group_fn_name)
#   (b) general field list:
#       (; fields = [ (; name, n_per_group, group, prior), ... ])
# where, per field:
#   name         — Symbol; unique per term; names the emitted block `b_<name>_<g>`
#   n_per_group  — K columns per group (the matrix is n_groups × K)
#   group        — (; arg_pos=Int) | (; kwarg=Symbol) | (; fn, fn_name=Symbol)
#                    how to find the grouping column (positional arg / kwarg /
#                    a synthesised computed column)
#   prior        — :correlated_normal (LKJ across columns, std_normal across
#                    groups; via ranef_correlated_draws)
#                | :iid_normal        (iid std_normal weights; via std_normal)
#                | (; dist, args, [lower], [upper])  element-wise prior over the
#                    matrix, reusing the scalar-prior dist-name table
#                    (`_sb_stan_dist_name`); `lower`/`upper` clamp the matrix.
#
# Use `import BayesianRegressionModels: _sb_term_group_block, _sb_emit_group_block_term!`
# when adding methods from a downstream module so the binding is extended.

# Default: no group block. Override for declaring terms. The 2-arg form defaults
# to the legacy type-only 1-arg form so existing declarations keep working.
_sb_term_group_block(_) = nothing
_sb_term_group_block(f, _call) = _sb_term_group_block(f)

# Toy term declaration: 2 correlated params per group, first arg is the group.
_sb_term_group_block(::typeof(sb_group_demo)) = (; n_per_group=2, group_arg_pos=1)

# Clamped / non-normal demo (the obs_scale shape, decision 10uz10q): a
# matrix<lower=0>[n_groups, 2] field with an element-wise Exponential prior.
_sb_term_group_block(::typeof(sb_group_clamped_demo)) = (; fields=[
    (; name=:obs_scale_demo, n_per_group=2, group=(; arg_pos=1),
       prior=(; dist=Exponential, args=(1.0,), lower=0.)),
])

_brm_prepares_term(::ExprColumn{typeof(sb_group_demo)}) = true
_brm_prepares_term(::ExprColumn{typeof(sb_group_clamped_demo)}) = true
_brm_prepare_term(term::ExprColumn{typeof(sb_group_demo)}, target, context) =
    _brm_prepare_structured_term(term, target, context,
        _sb_term_group_block(sb_group_demo, term))
_brm_prepare_term(term::ExprColumn{typeof(sb_group_clamped_demo)}, target, context) =
    _brm_prepare_structured_term(term, target, context,
        _sb_term_group_block(sb_group_clamped_demo, term))
function _brm_replay_structured_demo(training, context)
    fields = map(training.state.fields) do field
        raw = context.data[field.source]
        merge(field, (; idx=_brm_apply_levels(field.levels, raw)))
    end
    _BRMPreparedTerm(training.callable, training.source,
        merge(training.state, (; fields=Tuple(fields))), training.dependencies)
end
for demo in (sb_group_demo, sb_group_clamped_demo)
    @eval _brm_replay_term(::typeof($demo), training,
                           fresh::Union{_BRMPreparedTerm,ExprColumn},
                           context::_BRMBackendContext) =
        _brm_replay_structured_demo(training, context)
end

# Emit hook for structured-latent terms. `block_info` carries a `fields` map
# (field-name => (; block_name, idx_name, n_per_group)); for single-field terms
# the lone field's keys are ALSO spliced at top level so legacy consumers that
# destructure `(; block_name, idx_name)` keep working unchanged.
# Default errors so a term with a declaration but no emit method is caught early.
_sb_emit_group_block_term!(stmts, data, target, f, rhs_e, block_info) =
    error("sbimpl: `$(nameof(f))` declared a structured-latent block but has no ",
          "`_sb_emit_group_block_term!` method — define one.")

# Toy term emit: thread group_block + group_idx into sb_group_demo_slic.
function _sb_emit_group_block_term!(stmts, data, target, ::typeof(sb_group_demo),
                                     rhs_e, block_info)
    (; block_name, idx_name) = block_info
    push!(stmts, :($target ~ sb_group_demo_slic(;
        group_block=$block_name, group_idx=$idx_name)))
end

# Clamped-demo emit: thread the matrix<lower=0> exponential block into the slic.
function _sb_emit_group_block_term!(stmts, data, target, ::typeof(sb_group_clamped_demo),
                                     rhs_e, block_info)
    info = block_info.fields[:obs_scale_demo]
    push!(stmts, :($target ~ sb_group_clamped_demo_slic(;
        group_block=$(info.block_name), group_idx=$(info.idx_name))))
end

# Built-in prior families on a missing-LHS sampling statement (e.g.
# `coef_a ~ Horseshoe()`). Returns `true` if it consumed the binding,
# `false` otherwise (then `_sb_linear_predictor!` runs).

function _sb_emit_prior!(stmts, target, ::Type{<:Horseshoe}, op)
    spec = _brm_horseshoe_spec(target, getargs(op), getkwargs(op); prefix="sbimpl")
    if isempty(getkwargs(op))
        push!(stmts, :($target ~ _sb_horseshoe()))
    else
        local_scale = _sb_effect_prior_arg(spec.local_scale)
        global_scale = _sb_effect_prior_arg(spec.global_scale)
        push!(stmts, :($target ~ _sb_horseshoe_scaled(;
            local_scale=$local_scale, global_scale=$global_scale)))
    end
    true
end

# The prior uses the same exact density/RNG as an observation. The family
# declares its support `[mu - pi, mu + pi]` itself, a sampled mean included
# (`autokwargs` above), so only a bound that narrows it is spelled, intersected
# with the support, and that one restricts the prior.
function _sb_emit_prior!(stmts, target, ::Type{<:VonMises}, op)
    args = map(_sb_effect_prior_arg, getargs(op))
    mu, kappa = _sb_stan_dist_args(VonMises, args)
    bounds = _sb_prior_bound_keywords(target, VonMises, getkwargs(op))
    supplied = Dict(kw.args[1] => kw.args[2] for kw in bounds.args)
    narrowing = Pair{Symbol,Any}[]
    for (key, f, side) in ((:lower, max, :-), (:upper, min, :+))
        haskey(supplied, key) || continue
        support = mu isa Real ? (side === :- ? mu - pi : mu + pi) :
            Expr(:call, side, mu, Float64(pi))
        bound = _sb_bound_intersection(f, support, supplied[key])
        bound isa Real && bound == support && continue
        push!(narrowing, key => bound)
    end
    rhs = Expr(:call, brm_von_mises, mu, kappa, 0.0, 0.0, 0)
    isempty(narrowing) || insert!(rhs.args, 2,
        _sb_prior_bound_keywords(target, VonMises, (; narrowing...)))
    push!(stmts, Expr(:call, :~, target, rhs))
    true
end

# The prior uses the same exact density/RNG as an observation. The family
# declares its positive-half-line support itself (`autokwargs` above), so only a
# bound that narrows it is spelled, and that one restricts the prior.
function _sb_emit_prior!(stmts, target, ::Type{<:InverseGaussian}, op)
    length(getargs(op)) in (0, 1, 2) || error(
        "sbimpl: `InverseGaussian` expects `InverseGaussian()`, " *
        "`InverseGaussian(mu)`, or `InverseGaussian(mu, lambda)`, got " *
        "$(length(getargs(op))) positional arguments")
    args = map(_sb_effect_prior_arg, getargs(op))
    mu, lambda = _sb_stan_dist_args(InverseGaussian, args)
    bounds = _sb_prior_bound_keywords(target, InverseGaussian, getkwargs(op))
    supplied = Dict(kw.args[1] => kw.args[2] for kw in bounds.args)
    narrowing = Pair{Symbol,Any}[]
    if haskey(supplied, :lower)
        lower = _sb_bound_intersection(max, 0.0, supplied[:lower])
        lower == 0.0 || push!(narrowing, :lower => lower)
    end
    haskey(supplied, :upper) && push!(narrowing, :upper => supplied[:upper])
    rhs = Expr(:call, brm_inverse_gaussian, mu, lambda)
    isempty(narrowing) || insert!(rhs.args, 2,
        _sb_prior_bound_keywords(target, InverseGaussian, (; narrowing...)))
    push!(stmts, Expr(:call, :~, target, rhs))
    true
end
# Generic scalar prior via a Distributions.jl constructor on the RHS
# (e.g. `coef_a ~ Normal(0, 0.1)`). Reuses the same family -> Stan-name
# table the likelihood path uses (`_sb_stan_dist_name`), so adding a
# new family extends both paths in one place. Args are literals or
# already-bound parameter symbols (no data materialisation in prior
# context), so we walk them directly without dragging in the full
# `_sb_scalar_expr` reducer.
function _sb_emit_prior!(stmts, target, ::Type{D}, op) where {D <: Distribution}
    _sb_emit_distribution_prior!(stmts, target, D, op)
end
function _sb_emit_distribution_prior!(stmts, target, constructor, op)
    # Lower Julia-side formula nodes first, then normalize constructor defaults
    # and parameterizations.  Some translations (scale -> inverse scale,
    # probability -> odds) create Stan expressions, so applying `_sb_prior_arg`
    # afterwards would mistake those already-lowered Exprs for formula nodes.
    prior_args = map(_sb_effect_prior_arg, getargs(op))
    kwargs = getkwargs(op)
    ordinary = (; (key => _sb_effect_prior_arg(value) for (key, value) in pairs(kwargs)
                   if !(key in (:lower, :upper)))...)
    bounds = (; (key => value for (key, value) in pairs(kwargs)
                 if key in (:lower, :upper))...)
    rhs = _sb_stan_distribution_call(constructor, prior_args, ordinary)
    if !isempty(bounds)
        # Declaration bounds define support while leaving the ordinary family
        # kernel unchanged. In particular, a positive parameter with a Normal
        # prior is not silently changed into a normalized truncated Normal;
        # sampled hyperparameters are therefore valid here as well.
        insert!(rhs.args, 2, _sb_prior_bound_keywords(target, constructor, bounds))
    end
    push!(stmts, Expr(:call, :~, target, rhs))
    true
end
function _sb_emit_prior!(stmts, target, constructor, op)
    isnothing(brm_distribution_type(constructor)) && return false
    _sb_emit_distribution_prior!(stmts, target, constructor, op)
end


_sb_real_bound_function(::typeof(max)) = :fmax
_sb_real_bound_function(::typeof(min)) = :fmin
function _sb_bound_intersection(f, a, b)
    a isa Real && b isa Real && return f(Float64(a), Float64(b))
    Expr(:call, _sb_real_bound_function(f), a, b)
end

function _sb_apply_prior_bounds!(stmt, prior::ExprColumn;
                                 lower::Union{Nothing,Real}, upper::Union{Nothing,Real}=nothing)
    rhs = stmt.args[3]
    parameters = length(rhs.args) >= 2 && rhs.args[2] isa Expr &&
                 rhs.args[2].head === :parameters ? rhs.args[2] : nothing
    bounds = Dict{Symbol,Any}()
    if !isnothing(parameters)
        for kw in parameters.args
            kw isa Expr && kw.head === :kw && kw.args[1] in (:lower, :upper) || continue
            bounds[kw.args[1]] = kw.args[2]
        end
    end
    existing_lower = get(bounds, :lower, nothing)
    lower = isnothing(lower) ? existing_lower :
        (isnothing(existing_lower) ? Float64(lower) :
         _sb_bound_intersection(max, Float64(lower), existing_lower))
    existing_upper = get(bounds, :upper, nothing)
    upper = isnothing(upper) ? existing_upper :
            (isnothing(existing_upper) ? Float64(upper) :
             _sb_bound_intersection(min, existing_upper, Float64(upper)))
    T = _as_distribution_type(getf(prior))
    if !isnothing(T) && T <: Uniform
        args = _sb_stan_dist_args(T, map(_sb_effect_prior_arg, getargs(prior)))
        length(args) == 2 || error("sbimpl: Uniform prior needs two support endpoints")
        all(x -> !(x isa Real) || isfinite(x), args) || error(
            "sbimpl: Uniform prior support endpoints must be finite")
        lower = isnothing(lower) ? args[1] : _sb_bound_intersection(max, lower, args[1])
        upper = isnothing(upper) ? args[2] : _sb_bound_intersection(min, upper, args[2])
    end
    lower isa Real && upper isa Real && lower >= upper && error(
        "sbimpl: prior bounds have empty support intersection")
    kws = Any[]
    isnothing(lower) || push!(kws, Expr(:kw, :lower, lower))
    isnothing(upper) || push!(kws, Expr(:kw, :upper, upper))
    isempty(kws) && return stmt
    if isnothing(parameters)
        insert!(rhs.args, 2, Expr(:parameters, kws...))
    else
        filter!(kw -> !(kw isa Expr && kw.head === :kw &&
                        kw.args[1] in (:lower, :upper)), parameters.args)
        append!(parameters.args, kws)
    end
    stmt
end

_sb_apply_positive_prior_bounds!(stmt, prior::ExprColumn) =
    _sb_apply_prior_bounds!(stmt, prior; lower=0.0)


# The `name ~ law` statement in the cell of the model-scope `plate ~ plate(...)`.
function _sb_plate_cell_law(body, plate::Symbol, name::Symbol)
    statement = only(s for s in body.args if Meta.isexpr(s, :call) &&
                     s.args[1] === :~ && s.args[2] === plate)
    cell = statement.args[3].args[2].args[2]
    only(s for s in cell.args if Meta.isexpr(s, :call) && s.args[1] === :~ &&
         _sb_bound_name(s.args[2]) === name)
end

"""
    _sb_emit_vector_prior!(stmts, data, target, f, op)

sbimpl extension hook for a VECTOR-valued parameter prior on a non-data LHS
(`diet_share ~ Dirichlet(3, 1.0)`). Return `true` to claim the binding, `false`
to fall through to the scalar `_sb_emit_prior!` seam and then to the
linear-predictor path.

It exists alongside `_sb_emit_prior!` rather than inside it because a
multivariate family's *shape* comes from its hyperparameters: Stan sizes
`simplex[K]` from the Dirichlet concentration, so the concentration has to be
registered in `data` — which the four-argument scalar seam has no access to.
Keeping the two seams separate also leaves every existing downstream
`_sb_emit_prior!` method's arity untouched.

**Use `import BayesianRegressionModels: _sb_emit_vector_prior!`** (not `using`)
when adding methods from a downstream module.
"""
_sb_emit_vector_prior!(_stmts, _data, _target, _f, _op) = false

# A prior that ships values of its own in the data block: a vector-valued law,
# or a `family_by` over one value. What it computes there (a Dirichlet's
# concentration, a `MvNormal`'s mean and scale, a data expression used as an
# argument, the codes and bounds of a `family_by`) is no column of the data, so
# each value is recorded: a frozen replay keeps it, a refit replay computes it
# again from the new data, as a declared length does (`:declared_extent`).
function _sb_emit_data_prior!(stmts, data, target, f, law)
    known = Set{Symbol}(keys(data))
    _sb_emit_vector_prior!(stmts, data, target, f, law) ||
        _sb_is_family_by(law) && _sb_emit_family_by_scalar!(stmts, data, target, law) ||
        return false
    context = get(data, _SB_PREPROC_KEY, nothing)
    context === nothing && return true
    recorded = context isa _SBPreprocContext ? context.recorded : context
    # The columns and fields the law names replay as themselves.
    named = _rk_raw_data_columns!(Dict{Symbol,Any}(), law)
    for key in setdiff!(Set{Symbol}(keys(data)), known, keys(recorded), keys(named))
        entry = _sb_frozen_preproc_entry(data, key, :prior_constant, target)
        isnothing(entry) ? (entry = PreprocEntry(:prior_constant,
            (; value=copy(data[key]), law), target, true)) :
            (data[key] = copy(entry.const_.value))
        _sb_record_preproc!(data, key, entry)
    end
    true
end

# The constants of the prior `law` of `target` on a refit replay, by data name.
# A scalar field the new data omits keeps its fitted value.
function _sb_refit_prior_constants(target::Symbol, law, df)
    function emitted(law)
        data, statements = Dict{Symbol,Any}(), Any[]
        _sb_emit_data_prior!(statements, data, target, getf(law), law)
        data, _sb_law_argument_names!(Symbol[], target, statements)
    end
    _, fitted = emitted(law)
    scalars = _sb_hook_scalar_columns!(Dict{Symbol,Any}(), law)
    filter!(field -> !_brm_df_has_column(df, first(field)), scalars)
    law = _brm_rebind_value(law, _BRMReplayData(df, scalars))
    data, names = emitted(law)
    # The names count numbers and arrays apart, so an argument that changes from one to the
    # other can take the name of its neighbour.
    names == fitted || error("sbimpl: reprocess: the law of `$target` has one number for all " *
        "entries where the fitted model has one for each, or the reverse. Build the model on " *
        "the new data.")
    data, law
end
# The names of a law's stored arguments in the order in which its statements read them.
_sb_law_argument_names!(out, _target, @nospecialize(_x)) = out
_sb_law_argument_names!(out, target, x::Union{Expr,Vector{Any}}) =
    (foreach(arg -> _sb_law_argument_names!(out, target, arg), x isa Expr ? x.args : x); out)
function _sb_law_argument_names!(out, target, x::Symbol)
    text, stem = string(x), string(target)
    startswith(text, stem) && occursin(r"^_(arg|number)[0-9]+$", SubString(text, ncodeunits(stem) + 1)) &&
        push!(out, x)
    out
end

_sb_lkj_covariance_factor_spec(target::Symbol, op::ExprColumn) =
    _brm_lkj_covariance_factor_spec(target, op; prefix="sbimpl")

Base.@nospecializeinfer function _sb_validate_covariance_factor_names(@nospecialize(brmi::BRMI))
    operation_names = Set{Symbol}(keys(brmi.operations))
    for (target, value) in pairs(brmi.operations)
        column = _as_named_column(value)
        isnothing(column) && continue
        op = parent(column)
        op isa ExprColumn && getf(op) === (~) || continue
        _, rhs = getargs(op, 2)
        rhs_e = _as_expr_column(rhs)
        isnothing(rhs_e) && continue
        getf(rhs_e) === LKJCovarianceFactor || continue
        reserved = (
            Symbol(target, :_n),
            Symbol(target, :_scales),
            Symbol(target, :_L_corr),
        )
        collision = findfirst(in(operation_names), reserved)
        isnothing(collision) || error(
            "sbimpl: `$target ~ LKJCovarianceFactor(...)` reserves emitted " *
            "binding `$(reserved[collision])`, but the formula also declares " *
            "or references that name. Rename `$target` or the colliding name.")
    end
    nothing
end

function _sb_emit_vector_prior!(stmts, data, target,
                                ::typeof(LKJCovarianceFactor), op)
    spec = _sb_lkj_covariance_factor_spec(target, op)
    n_key = Symbol(target, :_n)
    scale_name = Symbol(target, :_scales)
    corr_name = Symbol(target, :_L_corr)
    haskey(data, n_key) && error(
        "sbimpl: `$target ~ LKJCovarianceFactor(...)` reserves data key " *
        "`$n_key`, but that name is already used")
    data[n_key] = spec.K

    scale_statement = _sb_covariance_scale_statement(
        scale_name, n_key, getf(spec.scale_prior), spec.scale_prior)
    push!(stmts, scale_statement)
    corr_lhs = Expr(:(::), corr_name,
                    Expr(:ref, :cholesky_factor_corr, n_key))
    push!(stmts, Expr(:call, :~, corr_lhs,
                      Expr(:call, :lkj_corr_cholesky, _sb_effect_prior_arg(spec.shape))))
    push!(stmts, :($target = diag_pre_multiply($scale_name, $corr_name)))
    true
end

# `Omega ~ LKJCholesky(K, eta)`: a `cholesky_factor_corr[K]` parameter that a
# grouping factor's `cor=` reads by name. The dimension is a data scalar, as for
# `LKJCovarianceFactor`.
function _sb_emit_vector_prior!(stmts, data, target, ::Type{<:LKJCholesky}, op)
    spec = _brm_lkj_cholesky_spec(target, op; prefix="sbimpl")
    n_key = Symbol(target, :_n)
    haskey(data, n_key) && error(
        "sbimpl: `$target ~ LKJCholesky(...)` reserves data key `$n_key`, but " *
        "that name is already used")
    data[n_key] = spec.K
    lhs = Expr(:(::), target, Expr(:ref, :cholesky_factor_corr, n_key))
    push!(stmts, Expr(:call, :~, lhs,
        Expr(:call, :lkj_corr_cholesky, _sb_effect_prior_arg(spec.eta))))
    true
end

function _sb_covariance_scale_statement(target, n, _constructor, prior)
    stmts = Any[]
    _sb_emit_prior!(stmts, target, getf(prior), prior) || error(
        "sbimpl: covariance scale prior for `$target` has no Stan translation")
    stmt = _sb_apply_positive_prior_bounds!(only(stmts), prior)
    parameters = only(arg for arg in stmt.args[3].args
                      if arg isa Expr && arg.head === :parameters)
    pushfirst!(parameters.args, Expr(:kw, :n, n))
    _sb_restricted_prior!(stmt)
end

# Retain the established emitted declaration (and hence descriptor/cache id)
# for constant exponential scales. Every other call uses the generic prior
# rewrite above, including exponentials with sampled hyperparameters or bounds.
function _sb_covariance_scale_statement(target, n, ::Type{<:Exponential}, prior)
    args = getargs(prior)
    scale = isempty(args) ? 1.0 : length(args) == 1 ? only(args) : nothing
    if scale isa Real && isempty(getkwargs(prior))
        isfinite(scale) && scale > 0 || error(
            "sbimpl: covariance scale prior requires a finite positive scale")
        return Expr(:call, :~, target, Expr(:call, :exponential,
            Expr(:parameters, Expr(:kw, :n, n)), inv(Float64(scale))))
    end
    _sb_covariance_scale_statement(target, n, nothing, prior)
end

# `s ~ Dirichlet(alpha)` / `s ~ Dirichlet(K, a)` declares a SIMPLEX PARAMETER.
#
# This is the vector-valued sibling of the scalar-parameter prior path: the LHS
# is a non-data name, so the statement declares a new parameter rather than an
# observation. StanBlocks types the LHS of `~ dirichlet(alpha)` as
# `simplex[dims(alpha)[1]]` (`slic_stan/builtin.jl`, `dirichlet_lpdf(w::simplex[n],
# alpha::vector[n])`), so the declaration needs no size annotation of its own.
#
# The concentration goes into `data` under `<target>_alpha`, exactly as the R2D2
# prepass does for its explained-variance shares (`_sb_emit_r2d2_params!`). That
# keeps the emitted program's simplex size a data-block int rather than an
# inlined literal, and it is the shape whose stanc/BridgeStan acceptance R2D2
# already established.
#
# `Dirichlet` is deliberately NOT added to `_sb_stan_dist_name`: that table is
# shared with the observation-likelihood path, and a simplex-valued RESPONSE has
# no density/pointwise/predictive support here. A data-backed LHS therefore still
# reaches the loud "no `_sb_stan_dist_name` entry" family error.
function _sb_emit_vector_prior!(stmts, data, target, ::Type{<:Dirichlet}, op)
    args, kwargs = getargs(op), getkwargs(op)
    isempty(kwargs) || error("sbimpl: `$target ~ Dirichlet(...)` takes no keywords")
    # A concentration from the data is a constant (`_sb_dirichlet_alpha` below);
    # only one the model computes, such as a sampled scalar, is emitted here.
    if length(args) == 2 && !(_sb_dirichlet_data_value(last(args)) isa Real)
        dimension, concentration = args
        # The dimension may be a data field (`Dirichlet(n, a)` with `n` in the
        # data), read when the model is built, as `_sb_dirichlet_alpha` reads it.
        dimension = _sb_dirichlet_data_value(dimension)
        dimension isa Real && !(dimension isa Integer) && isinteger(dimension) &&
            (dimension = Int(dimension))
        dimension isa Integer && dimension >= 1 || error(
            "sbimpl: Dirichlet dimension for `$target` must be a positive integer ",
            "or a data field holding one, got `$(repr(dimension))`")
        alpha = Expr(:call, :rep_vector, _sb_effect_prior_arg(concentration), dimension)
        push!(stmts, Expr(:call, :~, target, Expr(:call, :dirichlet, alpha)))
        return true
    elseif length(args) == 1 && !(first(args) isa AbstractVector{<:Real})
        concentration = first(args)
        alpha = concentration isa AbstractVector ?
            Expr(:vect, map(_sb_effect_prior_arg, concentration)...) :
            _sb_scalar_expr(concentration, data)
        push!(stmts, Expr(:call, :~, target, Expr(:call, :dirichlet, alpha)))
        return true
    end
    alpha = _sb_dirichlet_alpha(target, args, kwargs)
    alpha_name = Symbol(target, :_alpha)
    haskey(data, alpha_name) && error(
        "sbimpl: `$target ~ Dirichlet(...)` needs the data name `$alpha_name` for ",
        "its concentration, but that name is already taken. Rename the parameter.")
    data[alpha_name] = alpha
    push!(stmts, :($target ~ dirichlet($alpha_name)))
    true
end

# Both Distributions.jl constructor forms, and nothing invented on top of them:
# `Dirichlet(alpha::AbstractVector)` and the symmetric `Dirichlet(K::Int, a::Real)`.
# The constant specialization preserves the established data and parameter
# names. Model-dependent concentration calls are emitted directly above.
function _sb_dirichlet_alpha(target, args, kwargs)
    isempty(kwargs) || error(
        "sbimpl: `$target ~ Dirichlet(...)` takes no keywords, got ",
        "$(collect(keys(kwargs))).")
    alpha = if length(args) == 1
        a = only(args)
        a isa AbstractVector{<:Real} || error(
            "sbimpl: `$target ~ Dirichlet(alpha)` needs a numeric concentration ",
            "vector literal, got $(typeof(a)). Concentrations are hyperparameters: ",
            "use `Dirichlet([a1, a2, ...])` or the symmetric `Dirichlet(K, a)`.",
            _sb_dirichlet_column_hint(a))
        collect(Float64, a)
    elseif length(args) == 2
        K, a = args
        # A dimension or concentration from the data (`Dirichlet(K, 1)` with
        # `K` a data field) is its value, read when the model is built.
        K, a = _sb_dirichlet_data_value(K), _sb_dirichlet_data_value(a)
        K isa Real && !(K isa Integer) && isinteger(K) && (K = Int(K))
        (K isa Integer && a isa Real) || error(
            "sbimpl: symmetric `$target ~ Dirichlet(K, a)` needs an integer ",
            "dimension and a real concentration, got ($(typeof(K)), $(typeof(a))).",
            _sb_dirichlet_column_hint(K), _sb_dirichlet_column_hint(a))
        fill(Float64(a), K)
    else
        error("sbimpl: `$target ~ Dirichlet(...)` takes either a concentration ",
              "vector `Dirichlet(alpha)` or a symmetric `Dirichlet(K, a)`; got ",
              "$(length(args)) positional arguments.")
    end
    length(alpha) >= 1 || error(
        "sbimpl: `$target ~ Dirichlet(...)` needs dimension >= 1, got ",
        "$(length(alpha)). A zero-element Dirichlet is undefined (no simplex).")
    # A one-element simplex (`Dirichlet([a])` / `Dirichlet(1, a)`) is allowed and
    # emits `simplex[1] $target; $target ~ dirichlet(...)` — deterministically
    # `[1.0]` with zero sampler dimensions, so it costs nothing and keeps ONE
    # uniform emission (no `dimension == 1 ? constant : simplex` branch).
    all(x -> isfinite(x) && x > 0, alpha) || error(
        "sbimpl: `$target ~ Dirichlet(...)` concentrations must be finite and ",
        "strictly positive, got $alpha.")
    alpha
end

# A `Dirichlet` argument that names a scalar data field is that field's value;
# anything else (a literal, a model value) is returned unchanged.
_sb_dirichlet_data_value(x) =
    x isa AbstractColumn && (v = _brm_data_value(x); v isa Real) ? v : x

# `@brm` is a MACRO over the formula block, so a bare Julia symbol on the RHS is
# parsed as a formula LOCAL (`@getproperty` falls back to a `NamedColumn`) rather
# than interpolated -- and `$` cannot rescue it, since `$` outside a quote is a
# Julia syntax error the macro never gets to see. `Dirichlet(3, alpha)` with a
# captured `alpha` therefore arrives here as a column carrier, and the bare type
# name in the message above reads like a BRM bug instead of the spelling trap it
# is. Name the trap when, and only when, that is what happened.
_sb_dirichlet_column_hint(_) = ""
_sb_dirichlet_column_hint(x::AbstractColumn) = string(
    " `$(_sb_dirichlet_arg_label(x))` is a formula-local column here, not the ",
    "surrounding Julia value: `@brm` is a macro over the block, so a bare symbol ",
    "is never interpolated (and there is no `\$` escape). Spell the concentration ",
    "as a literal.")

_sb_dirichlet_arg_label(x::AbstractColumn) = x isa NamedColumn ? name(x) : "that argument"

# `x ~ MvNormal(...)` on a non-data LHS declares a VECTOR PARAMETER (decision `187g4va`);
# `_brm_mvnormal_parts` reads its constructor shape, dimension, mean and scale. Stan form:
#
#   covariance Σ (also `MvNormal(Σ)`)  -> x ~ multi_normal(mu, Σ)
#   Diagonal(v) variances               -> x ~ normal(mu, sqrt.(v))   (vectorised)
#   λ * I                               -> x ~ normal(mu, sqrt(λ))
#   standard deviation(s) σ             -> x ~ normal(mu, σ)
#   zero mean                           -> mu = rep_vector(0, n)
#
# Data-valued arguments are registered under `<x>_mu` / `<x>_scale` (a data column is
# referenced by its own name, as the Dirichlet concentration is under `<x>_alpha`);
# parameter-bearing arguments are emitted as Stan expressions (`MvNormal(zeros(k), sig)`
# with a sampled `sig`). The LHS is emitted TYPED, `x::vector[<x>_n]`, so the declaration
# never rests on family-signature inference.
#
# `MvNormal` is deliberately NOT added to `_sb_stan_dist_name` (same reasoning as
# `Dirichlet`): that table is shared with the observation path, and a vector-valued
# RESPONSE keeps its own spelling (`MvNormalCholesky`, `[y1, y2] ~ ...`).
function _sb_emit_vector_prior!(stmts, data, target, ::Type{<:MvNormal}, op)
    n_key, mu_key, sc_key = Symbol(target, :_n), Symbol(target, :_mu), Symbol(target, :_scale)
    for key in (n_key, mu_key, sc_key)
        haskey(data, key) && error(
            "sbimpl: `$target ~ MvNormal(...)` reserves data key `$key`, but that name is ",
            "already used. Rename the parameter.")
    end
    (; n, mean, mean_arg, scale, scale_arg) = _brm_mvnormal_parts(target, op; prefix="sbimpl")
    data[n_key] = n

    mu_expr = if mean === :zero
        Expr(:call, :rep_vector, 0.0, n_key)
    elseif mean isa AbstractVector{<:Real}
        if mean_arg isa NamedColumn && parent(mean_arg) isa DataColumn
            _sb_scalar_expr(mean_arg, data)             # the data column, by its own name
        else
            data[mu_key] = collect(Float64, mean)
            mu_key
        end
    else
        _sb_scalar_expr(mean_arg, data)                 # parameter-bearing mean, as Stan
    end

    rhs = if scale isa Diagonal
        data[sc_key] = sqrt.(collect(Float64, diag(scale)))   # variances -> standard deviations
        Expr(:call, :normal, mu_expr, sc_key)
    elseif scale isa AbstractMatrix{<:Real}
        data[sc_key] = Matrix{Float64}(scale)
        Expr(:call, :multi_normal, mu_expr, sc_key)
    elseif scale isa UniformScaling
        Expr(:call, :normal, mu_expr, sqrt(Float64(scale.λ)))
    elseif scale isa AbstractVector{<:Real}
        data[sc_key] = collect(Float64, scale)
        Expr(:call, :normal, mu_expr, sc_key)
    elseif scale isa Real
        Expr(:call, :normal, mu_expr, Float64(scale))
    else
        # a model quantity: a sampled scalar scale such as `sig` (isotropic)
        Expr(:call, :normal, mu_expr, _sb_scalar_expr(scale_arg, data))
    end
    push!(stmts, Expr(:call, :~, Expr(:(::), target, Expr(:ref, :vector, n_key)), rhs))
    true
end

# A declared length read from the data sizes parameters, so a frozen replay keeps
# it and a refit replay computes it again from the new data (`:declared_extent`).
_sb_declare_extent!(data, key, n, _extent) = (data[key] = n; nothing)
function _sb_declare_extent!(data, key, n, extent::AbstractColumn)
    data[key] = n
    _sb_record_preproc!(data, key, PreprocEntry(:declared_extent, n, extent, true))
end

# A declared vector, `x[1:n] .~ Family.(args...)` (decision `19ssmud`), is
# Stan's `vector[n] x` with the scalar family vectorised over it:
#
#   x[1:n] .~ Normal.(0.0, 0.5; lower=0.0)      -> x::vector[x_n] ~ normal(lower=0.0, 0.0, 0.5)
#   x[1:n] .~ Normal.(0.0, s)                   -> x::vector[x_n] ~ normal(0.0, s)
#
# The length `n` is evaluated in Julia at build time from literals and data
# and shipped as data `<x>_n`. A data-vector argument (a data column by its
# own name, or a data-only expression such as `fill(0.5, n)`, evaluated and
# shipped as `<x>_arg<k>`) has `n` elements and applies elementwise; literals,
# scalar data and sampled scalars broadcast. The element law goes through the
# scalar prior seam, so declaration bounds, `truncated` and affine laws keep
# their scalar meaning; only the declaration gains its type.
function _sb_emit_vector_prior!(stmts, data, target, ::typeof(_brm_vector_prior), op)
    len, law = _brm_semantic_args(op)
    n_key = Symbol(target, :_n)
    haskey(data, n_key) && error(
        "sbimpl: `$target[1:n] .~ ...` reserves data key `$n_key`, but that name is ",
        "already used. Rename the parameter.")
    n = _brm_declared_vector_length(target, _brm_data_value(len); prefix="sbimpl")
    _sb_declare_extent!(data, n_key, n, len)
    law isa ExprColumn || error(
        "sbimpl: `$target[1:n] .~ ...` needs a scalar distribution, got `$law`.")
    _sb_is_family_by(law) &&
        return _sb_emit_family_by_vector!(stmts, data, target, law, n, n_key)
    element = _sb_vector_prior_element(data, target, law, n, _SBLawArguments())
    f = getf(element)
    scalar = Any[]
    _sb_emit_prior!(scalar, target, f, element) ||
        _sb_emit_custom_family_prior!(scalar, target, f, element) || error(
            "sbimpl: `$target[1:n] .~ ...`: the element law `$f` has no Stan translation.")
    statement = only(scalar)
    statement.args[2] = Expr(:(::), target, Expr(:ref, :vector, n_key))
    push!(stmts, _sb_restricted_prior!(statement))
    true
end

# `x[1:n] .~ family_by.(code, D1.(…), …)` (src/family_by.jl): a bare
# `vector[n]` declaration and one slice statement per law over the entries its
# code selects, `x[x_rows_k] ~ Dk(args[x_rows_k]…)`. The index arrays are
# transformed data computed from the code, so one Stan program serves every
# assignment of families; StanBlocks folds each slice's support (its family's,
# narrowed by any bounds) into the one declaration, and prior-only programs
# draw each slice from its own law. Every law goes through the scalar prior
# seam, so bounds, `truncated` and affine laws keep their scalar meaning.
_sb_is_family_by(law::ExprColumn) = getf(law) === family_by ||
    (getf(law) === truncated && !isempty(getargs(law)) &&
     first(getargs(law)) isa ExprColumn && getf(first(getargs(law))) === family_by)
_sb_is_family_by(_) = false

# The code and laws of a `family_by` prior, with its bounds moved into every
# law, as `_brm_family_by_parts` does for a prepared prior. `components` keeps
# each law's base, how it is bounded (`:plain`, `:restricted` for declaration
# bounds with the plain kernel, `:truncated`) and its bounds; `laws` spells
# each as the scalar prior seam reads it.
function _sb_family_by_parts(law::ExprColumn, target)
    prefix = "sbimpl"
    if getf(law) === truncated
        spec = _brm_response_modifier_plan(law; prefix="$prefix: `$target`")
        inner = spec.base
        outer = (; kind=:truncated, lower=spec.lower, upper=spec.upper)
    else
        kwargs = getkwargs(law)
        all(in((:lower, :upper)), keys(kwargs)) || error(
            "$prefix: `$target ~ family_by(…)` takes no keywords besides bounds")
        inner = isempty(kwargs) ? law : ExprColumn(family_by, getargs(law)...)
        outer = (; kind=isempty(kwargs) ? :plain : :restricted,
                   lower=get(kwargs, :lower, nothing), upper=get(kwargs, :upper, nothing))
    end
    inner isa ExprColumn && getf(inner) === family_by && isempty(getkwargs(inner)) || error(
        "$prefix: `$target` takes `family_by(code, D1, …)`, bounded by keywords or " *
        "wrapped in `truncated`")
    length(getargs(inner)) >= 2 || error(
        "$prefix: `$target ~ family_by(code, D1, D2, …)` needs a code and at least one law")
    code, laws = first(getargs(inner)), getargs(inner)[2:end]
    components = map(laws) do component
        own = _sb_family_by_component(component, target)
        outer.kind === :plain && return own
        own.kind === :plain || error(
            "$prefix: `$target`: bound either the whole `family_by` law or each of its laws, not both")
        (; base=own.base, outer...)
    end
    (; code, components, laws=map(_sb_family_by_law, components))
end

function _sb_family_by_component(component, target)
    component isa ExprColumn || error(
        "sbimpl: every law of `$target ~ family_by(…)` is a distribution call, got `$component`")
    # A law takes `restricted(D, lower, upper)` as a prior does.
    getf(component) === restricted && (component = _brm_restricted_law(component))
    if getf(component) === truncated
        spec = _brm_response_modifier_plan(component; prefix="sbimpl: `$target`")
        spec.base isa ExprColumn || error(
            "sbimpl: `$target`: a truncated `family_by` law needs a distribution call")
        return (; base=spec.base, kind=:truncated, lower=spec.lower, upper=spec.upper)
    end
    kwargs = getkwargs(component)
    any(in((:lower, :upper)), keys(kwargs)) || return (; base=component, kind=:plain,
        lower=nothing, upper=nothing)
    rest = (; (k => v for (k, v) in pairs(kwargs) if !(k in (:lower, :upper)))...)
    (; base=_brm_respelled(component, getargs(component)...; rest...), kind=:restricted,
       lower=get(kwargs, :lower, nothing), upper=get(kwargs, :upper, nothing))
end

function _sb_family_by_law(c)
    c.kind === :plain && return c.base
    bounds = (; (k => v for (k, v) in ((:lower, c.lower), (:upper, c.upper)) if !isnothing(v))...)
    c.kind === :truncated && return ExprColumn(truncated, c.base; bounds...)
    _brm_respelled(c.base, getargs(c.base)...; getkwargs(c.base)..., bounds...)
end

# The code as the Stan program reads it: a data column by its own name, an
# integer literal as written, a data-only expression evaluated at build and
# shipped as integer data `<target>_code`, so the program text never holds the
# assignment of families.
function _sb_family_by_code!(data, target, code, value)
    code isa Integer && return code
    code isa NamedColumn && return name(code)
    key = Symbol(target, :_code)
    haskey(data, key) && error(
        "sbimpl: `$target ~ family_by(…)` reserves data key `$key`, but that name is " *
        "already used. Rename the parameter.")
    data[key] = value isa AbstractVector ? collect(Int, value) : Int(value)
    key
end

# A cell's `family_by` codes, checked when the model is bound as a top-level
# code is (`_brm_family_by_check_code`): the generated family scores any code
# past `K - 1` by the last law, so a code outside `1:K` must never reach it.
# The code is an integer or a data column the cell reads (`code[i]`, one per
# row of the cell or one per cell): `names[j]` is the data key of the cell's
# input `params[j]`, holding one value per cell.
# A `~` whose target is a bare name the cell neither reads nor assigns
# declares a cell latent (`_sb_cell_prior_order`), whose law `family_by`
# does not choose (`_brm_cell_latent_family_by_error`).
function _sb_check_cell_family_by_codes(body, data, names, params, scope; kernel)
    columns = Dict(zip(params, names))
    assigned = Set{Symbol}()
    function assignments(x)
        x isa Expr || return
        x = _sb_cell_unwrap_local(x)
        Meta.isexpr(x, :(=), 2) && (name = _sb_bound_name(x.args[1])) !== nothing &&
            push!(assigned, name)
        x isa Expr && foreach(assignments, x.args)
    end
    foreach(assignments, body)
    wrappers = (weighted, truncated, censored, interval_censored)
    head(law) = Meta.isexpr(law, :call) ? _sb_cell_family_binding(scope, first(law.args)) : nothing
    function visit(x)
        x isa Expr || return
        if Meta.isexpr(x, :call, 3) && x.args[1] in (:~, :.~)
            target, law = x.args[2], x.args[3]
            while head(law) in wrappers && length(law.args) >= 2
                law = law.args[2]
            end
            if head(law) === family_by
                target isa Symbol && !haskey(columns, target) && !(target in assigned) &&
                    _brm_cell_latent_family_by_error("sbimpl", kernel, target)
                length(law.args) >= 3 &&
                    _sb_check_cell_family_by_code(target, law.args[2], length(law.args) - 2,
                        data, columns)
            end
        end
        foreach(visit, x.args)
    end
    foreach(visit, body)
end
function _sb_check_cell_family_by_code(target, code, K, data, columns)
    code isa Integer && return _brm_family_by_check_code(target, code, K, nothing; prefix="sbimpl")
    key = code isa Symbol ? get(columns, code, nothing) : nothing
    key !== nothing && haskey(data, key) || error(
        "sbimpl: the `family_by` code of `$target` must be integer data: in a `@plate` " *
        "cell, a data column the cell reads (`code[i]`); got `$code`")
    values = Any[v for cell in data[key] for v in (cell isa AbstractArray ? vec(cell) : (cell,))]
    _brm_family_by_check_code(target, values, K, length(values); prefix="sbimpl")
end

# A law's bounds met with its own support, as an entry's support is: a bound
# below a LogNormal's zero is that zero. Stan declares the vector's entries on
# these bounds (StanBlocks folds the slices' supports per coordinate), so an
# entry never leaves its law's support. A data vector of bounds is met entry by
# entry and shipped as data `<target>_<side>_<k>`.
function _sb_family_by_met_bounds(data, target, k, c, n)
    natural = _brm_family_by_natural_support(c.base, target; prefix="sbimpl")
    natural === nothing && return c   # `Uniform(a, b)` declares its own support
    function meet(side, f, edge, bound)
        (bound === nothing || isinf(edge)) && return bound
        value = _brm_data_value(bound)
        value isa Real && return f(edge, Float64(value))
        value isa AbstractVector{<:Real} || return _sb_bound_intersection(f, edge, bound)
        key = Symbol(target, :_, side, :_, k)
        haskey(data, key) && error(
            "sbimpl: `$target[1:n] .~ family_by.(…)` reserves data key `$key`, but that " *
            "name is already used. Rename the parameter.")
        data[key] = f.(edge, collect(Float64, value))
        NamedColumn(key, DataColumn(data[key]))
    end
    merge(c, (; lower=meet(:lower, max, natural[1], c.lower),
                upper=meet(:upper, min, natural[2], c.upper)))
end

# Read the arguments with one entry per element at the slice's entries.
function _sb_family_by_slice_args(x::Expr, rows, data, n)
    x.head === :call || x.head === :parameters || x.head === :kw || return x
    head_end = x.head === :call ? 1 : x.head === :kw ? 1 : 0
    Expr(x.head, x.args[1:head_end]...,
        (_sb_family_by_slice_args(a, rows, data, n) for a in x.args[head_end+1:end])...)
end
_sb_family_by_slice_args(x::Symbol, rows, data, n) =
    (value = get(data, x, nothing); value isa AbstractVector && length(value) == n) ?
        Expr(:ref, x, rows) : x
_sb_family_by_slice_args(x, _rows, _data, _n) = x

function _sb_emit_family_by_vector!(stmts, data, target, law, n, n_key)
    parts = _sb_family_by_parts(law, target)
    K = length(parts.laws)
    value = _brm_data_value(parts.code)
    value === nothing && error(
        "sbimpl: the `family_by` code of `$target` must be data or an expression over data only")
    value = _brm_family_by_check_code(target, value, K, n; prefix="sbimpl")
    code = _sb_family_by_code!(data, target, parts.code, value)
    push!(stmts, Expr(:(::), target, Expr(:ref, :vector, n_key)))
    counter = _SBLawArguments()
    for (k, c) in enumerate(parts.components)
        component = _sb_family_by_law(_sb_family_by_met_bounds(data, target, k, c, n))
        rows = Symbol(target, :_rows_, k)
        haskey(data, rows) && error(
            "sbimpl: `$target[1:n] .~ family_by.(…)` reserves the name `$rows`, but that " *
            "name is already used. Rename the parameter.")
        push!(stmts, Expr(:(=), rows, value isa AbstractVector ?
            Expr(:call, brm_family_by_rows, code, k) :
            Expr(:call, brm_family_by_all_rows, code, k, n_key)))
        element = _sb_vector_prior_element(data, target, component, n, counter)
        f = getf(element)
        scalar = Any[]
        _sb_emit_prior!(scalar, target, f, element) ||
            _sb_emit_custom_family_prior!(scalar, target, f, element) || error(
                "sbimpl: `$target[1:n] .~ family_by.(…)`: law $k `$f` has no Stan translation.")
        statement = only(scalar)
        statement.args[2] = Expr(:ref, target, rows)
        statement.args[3] = _sb_family_by_slice_args(statement.args[3], rows, data, n)
        push!(stmts, _sb_restricted_prior!(statement))
    end
    true
end

# `x ~ family_by(code, D1(…), …)` for one value: a `real` has no slices, so
# the program declares `x` once, inside the support of the law its code
# selects (narrowed by that law's bounds, picked from the code by
# `brm_family_by_pick`), and scores it with a generated family that branches on
# the code (`_sb_family_by_family`): `x ~ restricted(fam(code, args…); lower,
# upper)`, the plain kernel on the declared support. A truncated law carries
# its bounds as arguments and subtracts its mass there; a restricted law keeps
# its plain kernel (user pick 0q18o98).
function _sb_emit_family_by_scalar!(stmts, data, target, law)
    parts = _sb_family_by_parts(law, target)
    K = length(parts.components)
    value = _brm_data_value(parts.code)
    value === nothing && error(
        "sbimpl: the `family_by` code of `$target` must be data or an expression over data only")
    value = _brm_family_by_check_code(target, value, K, nothing; prefix="sbimpl")
    code = _sb_family_by_code!(data, target, parts.code, value)
    descriptions, actuals, lowers, uppers = Any[], Any[code], Any[], Any[]
    for (k, c) in enumerate(parts.components)
        f = getf(c.base)
        _brm_distribution_shape(c.base) == (Distributions.Univariate, Distributions.Continuous) ||
            error("sbimpl: law $k of `$target ~ family_by(…)` must be a continuous scalar law")
        translated = Any[]
        _sb_emit_prior!(translated, target, f, c.base) ||
            _sb_emit_custom_family_prior!(translated, target, f, c.base) || error(
                "sbimpl: law $k `$f` of `$target ~ family_by(…)` has no Stan translation")
        rhs = only(translated).args[3]
        Meta.isexpr(rhs, :call) && !any(a -> Meta.isexpr(a, :parameters), rhs.args[2:end]) ||
            error("sbimpl: law $k `$f` of `$target ~ family_by(…)` translates to `$rhs`, " *
                  "not a family call with positional arguments")
        call = (; name=rhs.args[1], args=rhs.args[2:end])
        lower = isnothing(c.lower) ? nothing : _sb_effect_prior_arg(c.lower)
        upper = isnothing(c.upper) ? nothing : _sb_effect_prior_arg(c.upper)
        lower, upper = _sb_open_bounds(lower, upper)
        truncation = c.kind === :truncated ? (!isnothing(lower), !isnothing(upper)) :
            (false, false)
        push!(descriptions, (; family=_sb_mixture_component_selector(c.base, call),
                               n_args=length(call.args), int_positions=(), truncation))
        append!(actuals, call.args)
        truncation[1] && push!(actuals, lower)
        truncation[2] && push!(actuals, upper)
        natural = _brm_family_by_natural_support(c.base, target; prefix="sbimpl")
        natural === nothing && (natural = (call.args[1], call.args[2]))   # Uniform(a, b)
        push!(lowers, isnothing(lower) ? natural[1] : natural[1] == -Inf ? lower :
            _sb_bound_intersection(max, natural[1], lower))
        push!(uppers, isnothing(upper) ? natural[2] : natural[2] == Inf ? upper :
            _sb_bound_intersection(min, natural[2], upper))
    end
    pick(values) = allequal(values) ? first(values) :
        foldr(((k, v), rest) -> Expr(:call, brm_family_by_pick, code, k, v, rest),
              collect(enumerate(values))[1:end-1]; init=last(values))
    lower, upper = pick(lowers), pick(uppers)
    bounds = (; (key => (v isa Real ? float(v) : v)
                 for (key, v) in ((:lower, lower), (:upper, upper))
                 if !(v isa Real && isinf(v)))...)
    # Bounds every law shares as numbers are the family's own support; bounds
    # the code chooses, or that read data or parameters, bound the declaration.
    shared = lower isa Real && upper isa Real
    family = _sb_family_by_family(Tuple(descriptions), false;
        support=shared ? bounds : (;))
    call = Expr(:call, family, actuals...)
    push!(stmts, Expr(:call, :~, target,
        shared || isempty(bounds) ? call : _sb_family_by_restricted(call, bounds)))
    true
end

# A `family_by` law outside a declared parameter (`x ~ …`, `x[1:n] .~ …`) or a
# response, such as a term's hyperparameter prior: a code chooses the law of
# a whole value, which those priors do not declare.
_sb_emit_prior!(stmts, target, ::typeof(family_by), op) = error(
    "sbimpl: `$target`: `family_by` chooses the law of a declared parameter " *
    "(`x ~ family_by(…)`, `x[1:n] .~ family_by.(…)`) or of a response; declare the " *
    "value as its own parameter and read it here")

function _sb_matrix_extent_keys!(data, target, op)
    m, n = _brm_declared_matrix_size(target, op; prefix="sbimpl")
    keys = (Symbol(target, :_m), Symbol(target, :_n))
    for key in keys
        haskey(data, key) && error(
            "sbimpl: the declared matrix `$target` reserves data key `$key`, but that ",
            "name is already used. Rename the parameter.")
    end
    for (key, value, extent) in zip(keys, (m, n), getargs(op))
        _sb_declare_extent!(data, key, value, extent)
    end
    (; m, n, keys)
end

function _sb_emit_vector_prior!(stmts, data, target, ::typeof(_brm_matrix_prior), op)
    law = last(_brm_semantic_args(op))
    extents = _sb_matrix_extent_keys!(data, target, op)
    law isa ExprColumn || error(
        "sbimpl: `$target[1:m, 1:n] .~ ...` needs a scalar distribution, got `$law`.")
    element = _sb_vector_prior_element(data, target, law, extents, _SBLawArguments())
    f = getf(element)
    scalar = Any[]
    _sb_emit_prior!(scalar, target, f, element) ||
        _sb_emit_custom_family_prior!(scalar, target, f, element) || error(
            "sbimpl: `$target[1:m, 1:n] .~ ...`: the element law `$f` has no Stan translation.")
    statement = only(scalar)
    statement.args[2] = Expr(:(::), target, Expr(:ref, :matrix, extents.keys...))
    push!(stmts, _sb_restricted_prior!(statement))
    true
end

function _sb_emit_vector_prior!(stmts, data, target,
        marker::Union{typeof(_brm_matrix_rows_prior),typeof(_brm_matrix_cols_prior)}, op)
    law = last(getargs(op, 3))
    rows = marker === _brm_matrix_rows_prior
    extents = _sb_matrix_extent_keys!(data, target, op)
    slices = Symbol(target, rows ? :_rows : :_cols)
    haskey(data, slices) && error(
        "sbimpl: the declared matrix `$target` names its $(rows ? "rows" : "columns") ",
        "`$slices`, but that name is already used. Rename the parameter.")
    scalar = Any[]
    _sb_emit_vector_prior!(scalar, data, slices, getf(law), law) || error(
        "sbimpl: `$(rows ? "eachrow" : "eachcol")($target[1:m, 1:n]) .~ ...`: the slice ",
        "law `$(getf(law))` has no Stan translation.")
    count, length = rows ? (extents.m, extents.n) : (extents.n, extents.m)
    alpha = get(data, Symbol(slices, :_alpha), nothing)
    alpha === nothing || Base.length(alpha) == length || error(
        "sbimpl: `$(rows ? "eachrow" : "eachcol")($target[1:$(extents.m), 1:$(extents.n)]) ",
        ".~ Dirichlet(...)`: each $(rows ? "row" : "column") has $length entries, but the ",
        "Dirichlet concentration has $(Base.length(alpha))")
    statement = only(scalar)
    statement.args[2] = Expr(:(::), slices,
        Expr(:ref, :simplex, (rows ? extents.keys : reverse(extents.keys))...))
    push!(stmts, statement)
    push!(stmts, Expr(:(=), target,
        Expr(:call, rows ? brm_rows_matrix : brm_cols_matrix, slices)))
    true
end

function _sb_vector_prior_element(data, target, law::ExprColumn, n, counter)
    arg(x) = _sb_vector_prior_arg(data, target, x, n, counter)
    _brm_respelled(law, map(arg, getargs(law))...; map(arg, getkwargs(law))...)
end
_sb_vector_prior_arg(_data, _target, x, _n, _counter) = x
function _sb_vector_prior_arg(_data, target, x::NamedColumn, n::Integer, _counter)
    value = _brm_data_value(x)
    value isa AbstractVector && _sb_vector_prior_length_check(target, x, value, n)
    x
end
function _sb_vector_prior_arg(data, target, x::ExprColumn, n::Integer, counter)
    # A nested law (`truncated(Normal(...), lo, hi)`) keeps its own arguments.
    _brm_prior_constructor(getf(x)) &&
        return _sb_vector_prior_element(data, target, x, n, counter)
    value = _brm_data_value(x)
    value isa Real && !_sb_reads_data(x) && return value
    value isa AbstractVector{<:Real} && _sb_vector_prior_length_check(target, x, value, n)
    value isa Union{Real,AbstractVector{<:Real}} || return x   # a sampled value, emitted as Stan
    _sb_vector_prior_data!(data, target, counter, _sb_law_data(value), "$target[1:n]")
end
# How many arguments of a law are data of their own: arrays, `<x>_arg<k>`, and numbers,
# `<x>_number<k>`. Saved fits have the numbers of the arrays.
mutable struct _SBLawArguments
    arrays::Int
    numbers::Int
end
_SBLawArguments() = _SBLawArguments(0, 0)
_sb_law_argument!(counter, ::Real) = Symbol(:_number, counter.numbers += 1)
_sb_law_argument!(counter, ::AbstractArray) = Symbol(:_arg, counter.arrays += 1)
# A whole number stays one: a law of the user's can ask for it. Stan's have 32 bits.
_sb_law_data(value::Integer) =
    typemin(Int32) <= value <= typemax(Int32) ? Int(value) : Float64(value)
_sb_law_data(value::Real) = Float64(value)
_sb_law_data(value::AbstractVector) = Float64.(value)
# What Julia computes from the data for a law is data too, so that new data replace it.
function _sb_vector_prior_data!(data, target, counter, value, written)
    key = Symbol(target, _sb_law_argument!(counter, value))
    haskey(data, key) && error("sbimpl: `$written .~ ...` reserves data key `$key`, but that ",
        "name is already used. Rename the parameter.")
    data[key] = value
    NamedColumn(key, DataColumn(value))
end
_sb_reads_data(@nospecialize(_x)) = false
_sb_reads_data(x::NamedColumn) = parent(x) isa DataColumn
_sb_reads_data(@nospecialize(x::ExprColumn)) =
    any(_sb_reads_data, _brm_operands(getargs(x))) || any(_sb_reads_data, _brm_operands(getkwargs(x)))
_sb_vector_prior_length_check(target, arg, value, n) = length(value) == n || error(
    "sbimpl: `$target[1:$n] .~ ...`: the argument `$arg` has $(length(value)) ",
    "elements, not $n.")

# An argument of a declared matrix's element law (`extents`, from
# `_sb_matrix_extent_keys!`) reads as Julia's broadcast against the declaration
# reads it: a scalar for every entry, a column (`m` entries, or `m × 1`) down
# every column, a row (`1 × n`) along every row, an `m × n` value entry by
# entry. StanBlocks' matrix variate takes each argument as a scalar or a matrix
# of the variate's own shape (its `_check_matrix_variate_args`), so a data
# argument ships broadcast to that shape, as `<x>_arg<k>`, and a model value's
# column or row is repeated in Stan (`rep_matrix`). Declaration bounds are
# arguments too: `matrix<lower=L>[m, n]` takes `L` of the same shape.
function _sb_vector_prior_arg(data, target, x::Union{NamedColumn,ExprColumn},
        extents::NamedTuple, counter)
    x isa ExprColumn && _brm_prior_constructor(getf(x)) &&
        return _sb_vector_prior_element(data, target, x, extents, counter)
    dims = (extents.m, extents.n)
    value = _brm_data_value(x)
    value isa Real && return x isa NamedColumn ? x : !_sb_reads_data(x) ? value :
        _sb_vector_prior_data!(data, target, counter, _sb_law_data(value), "$target[1:m, 1:n]")
    shape = value isa AbstractArray{<:Real} ? size(value) : _brm_entry_shape(x)
    # No shape known here (or a row count only the fitted model has):
    # StanBlocks checks it.
    shape isa Tuple{Vararg{Int}} || return x
    shape === () && return x
    problem = _brm_element_shape_problem("sbimpl", target, x, shape, dims)
    problem === nothing || error(problem)
    if value isa AbstractArray{<:Real}
        x isa NamedColumn && shape == dims && return x
        return _sb_vector_prior_data!(data, target, counter, Float64.(value) .+ zeros(dims),
            "$target[1:m, 1:n]")
    end
    rows, cols = length(shape) == 2 ? shape : (only(shape), 1)
    rows == 1 && extents.m != 1 && (x = ExprColumn(_sb_repeat_rows, x, first(extents.keys)))
    cols == 1 && extents.n != 1 && (x = ExprColumn(_sb_repeat_columns, x, last(extents.keys)))
    x
end
# A model value's row, repeated down `m` rows, and its column (or vector),
# repeated across `n` columns: Julia's broadcast of it against a declared
# matrix, spelled `rep_matrix` in Stan. The extent is the data key that holds it.
_sb_repeat_rows(x, m) = repeat(reshape(x, 1, :), m, 1)
_sb_repeat_columns(x, n) = repeat(reshape(x, :, 1), 1, n)
_sb_julia_stan_call(::typeof(_sb_repeat_rows), args) =
    Expr(:call, :rep_matrix, Expr(:call, :to_row_vector, first(args)), last(args))
_sb_julia_stan_call(::typeof(_sb_repeat_columns), args) =
    Expr(:call, :rep_matrix, Expr(:call, :to_vector, first(args)), last(args))

# Affine priors and observations share the complete base-call transformation.
function _sb_emit_prior!(stmts, target, ::Type{<:LocationScale}, op)
    loc, scale, base = _sb_location_scale_parts(getargs(op))
    rhs = _sb_affine_call(loc, scale, base, _sb_effect_prior_arg)
    isempty(getkwargs(op)) || insert!(rhs.args, 2,
        _sb_prior_bound_keywords(target, LocationScale, getkwargs(op)))
    push!(stmts, Expr(:call, :~, target, rhs))
    true
end

# Prior-arg lowering. Literals pass through; bare-Symbol references
# (already-bound parameter names) pass through; nested expressions
# recursively lower. Named model values retain their identities and raw-data
# references refer to the common context's already-materialized inputs.
_sb_prior_arg(x::Real) = x
_sb_prior_arg(x::Symbol) = x
# Inside an HSGP submodel the term's validity floor is its `rho_lower` input.
_sb_prior_arg(::_BRMLengthScaleFloor) = :rho_lower
_sb_prior_arg(x::NamedColumn) = _sb_prior_arg_named(x, parent(x))
# An unbound `Inf` (a truncation bound) is Julia's number, which StanBlocks
# renders as Stan's infinity; a bare name would resolve to a Main Float64.
_sb_prior_arg_named(x, ::MissingColumn) = name(x) === :Inf ? Inf : name(x)
_sb_prior_arg_named(x, ::DataColumn) = name(x)
_sb_prior_arg_named(x, ::ExprColumn{typeof(assign)}) = _sb_stored_name(x)
# After a formula-local prior has been parsed, later references carry that
# declaration as their backing expression rather than a MissingColumn.
# Keep its identity; the consuming expression owns scalar/vector shape checks.
function _sb_prior_arg_named(x, op::ExprColumn{typeof(~)})
    lhs_raw, rhs_raw = getargs(op, 2)
    lhs = _as_named_column(lhs_raw)
    rhs = _as_expr_column(rhs_raw)
    if !isnothing(lhs) && parent(lhs) isa MissingColumn &&
       name(lhs) === name(x) && !isnothing(rhs) &&
       _brm_prior_expression(rhs)
        return name(x)
    end
    # A reference to an already-declared model value: a linear predictor, a
    # distributional parameter, a kernel result, or another prior — anything a
    # `~` declares under a plain (or unary-link-wrapped) name. It is emitted
    # separately, so the consuming statement references it by name. This is
    # what lets an observation with unbound response data (`y` omitted from
    # the dataframe) lower its predictor-backed arguments instead of refusing:
    # the statement emits verbatim and StanBlocks forward-simulates the
    # unbound LHS. Data-backed observations referenced as args behave exactly
    # as in likelihoods. Decorated responses (`mi`/joint) stay refused: they
    # have no plain emitted name to reference.
    inner = _sb_prior_arg_declared_name(lhs_raw)
    if !isnothing(inner) && inner === name(x)
        return name(x)
    end
    error(_sb_prior_arg_backing_error(x, op))
end
# The plain name a `~` declaration binds, unwrapping one link function
# (`log(y_scale) ~ 1 + source` binds `y_scale`, recovered after emission).
# Anything else (decorated or multi-arg LHS) has no such name.
_sb_prior_arg_declared_name(lhs::NamedColumn) = name(lhs)
function _sb_prior_arg_declared_name(lhs::ExprColumn)
    args = getargs(lhs)
    length(args) == 1 || return nothing
    inner = only(args)
    inner isa NamedColumn ? name(inner) : nothing
end
_sb_prior_arg_declared_name(_) = nothing
function _sb_is_scalar_prior(prior::ExprColumn)
    family = getf(prior)
    family === Horseshoe && return true
    family === LKJCovarianceFactor && return false
    _brm_prior_expression(prior) || return false
    _brm_distribution_shape(prior) ==
        (Distributions.Univariate, Distributions.Continuous)
end
_sb_prior_arg_named(x, d) = error(
    _sb_prior_arg_backing_error(x, d))
_sb_prior_arg_backing_error(x, d) = string(
    "sbimpl: prior arg `$(name(x))` is backed by $(typeof(d)); ",
    "prior args must be literals, data, or already-declared model values.")
function _sb_prior_arg(x::ExprColumn)
    logic = _sb_flag_arithmetic(x)
    logic === nothing ? _sb_prior_call(x, map(_sb_prior_arg, getargs(x)), map(_sb_prior_arg, getkwargs(x))) :
        _sb_prior_arg(logic)
end
_sb_prior_arg(x::AbstractVector) = _sb_list(x, map(_sb_prior_arg, x))
_sb_prior_arg(x) = error("sbimpl: unsupported prior-arg shape $(typeof(x))")

# LHS backed by real data => this is a likelihood. Record the observed values
# under the formula name in `data` and emit `key ~ dist(args...)`.
_sb_sampling!(stmts, data, key, lhs::NamedColumn, rhs; id_lookup=_sb_empty_id_lookup(), obs_n=nothing, cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(), group_block_lookup=Dict(), effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(), mod::Module=@__MODULE__) =
    _sb_sampling_backed!(stmts, data, key, parent(lhs), rhs; id_lookup, obs_n,
                         cv_groups, centered_groups, group_block_lookup,
                         effect_overrides, r2d2, mod)

function _sb_joint_factor_reference(target::Symbol, factor, K::Int)
    factor isa NamedColumn || error(
        "sbimpl: `MvNormalCholesky` factor for joint response `$target` must " *
        "name an earlier `LKJCovarianceFactor` declaration, got " *
        "$(typeof(factor))")
    declaration = parent(factor)
    declaration isa ExprColumn && getf(declaration) === (~) || error(
        "sbimpl: joint-response factor `$(name(factor))` must be declared " *
        "before `$target` with `~ LKJCovarianceFactor(...)`")
    lhs, rhs = getargs(declaration, 2)
    lhs isa NamedColumn && parent(lhs) isa MissingColumn || error(
        "sbimpl: joint-response factor `$(name(factor))` must be a sampled " *
        "parameter, not observed data")
    rhs isa ExprColumn && getf(rhs) === LKJCovarianceFactor || error(
        "sbimpl: joint-response factor `$(name(factor))` is not backed by " *
        "`LKJCovarianceFactor(...)`")
    spec = _sb_lkj_covariance_factor_spec(name(factor), rhs)
    spec.K == K || error(
        "sbimpl: joint response `$target` has $K ordered outcomes but factor " *
        "`$(name(factor))` has dimension $(spec.K)")
    name(factor)
end


_sb_joint_mean_rows_expr(target, mean_arg, data) =
    Expr(:call, :brm_joint_mean_rows, _sb_scalar_expr(mean_arg, data), Symbol(target, :_n))

function _sb_joint_mean_reference(target::Symbol, outcome::Symbol, mean_arg::Real,
                                  data, nobs::Int)
    isfinite(mean_arg) || error("sbimpl: mean for joint outcome `$outcome` must be finite")
    (; expression=_sb_joint_mean_rows_expr(target, mean_arg, data), sources=())
end
function _sb_joint_mean_reference(target::Symbol, outcome::Symbol, mean_arg::ExprColumn,
                                  data, nobs::Int)
    source_lengths = Tuple{Symbol,Int}[]
    _brm_collect_data_lengths!(source_lengths, mean_arg)
    all(pair -> last(pair) == nobs, source_lengths) || error(
        "sbimpl: joint mean for `$outcome` has data sources on different row axes")
    (; expression=_sb_joint_mean_rows_expr(target, mean_arg, data),
       sources=Tuple(unique(first.(source_lengths))))
end
function _sb_joint_mean_reference(target::Symbol, outcome::Symbol, mean_arg,
                                  data, nobs::Int)
    mean_arg isa NamedColumn || error(
        "sbimpl: mean for joint outcome `$outcome` in `$target` must be a " *
        "named, row-aligned predictor (for example `mu_$outcome ~ ...`), got " *
        "$(typeof(mean_arg))")
    backing = parent(mean_arg)
    if backing isa DataColumn
        values = parent(backing)
        values isa AbstractVector && length(values) == nobs || error(
            "sbimpl: data-backed mean `$(name(mean_arg))` for joint outcome " *
            "`$outcome` must have $nobs rows")
    elseif backing isa ExprColumn && getf(backing) === (~)
        lhs, rhs = getargs(backing, 2)
        rhs_e = _as_expr_column(rhs)
        if lhs isa NamedColumn && parent(lhs) isa MissingColumn &&
           !isnothing(rhs_e) &&
           (getf(rhs_e) === LKJCovarianceFactor || _sb_is_scalar_prior(rhs_e) ||
            _brm_prior_expression(rhs_e))
            shape = _brm_distribution_shape(rhs_e)
            (getf(rhs_e) === LKJCovarianceFactor ||
             (!isnothing(shape) && first(shape) === Distributions.Matrixvariate)) && error(
                "sbimpl: mean for joint outcome `$outcome` must be scalar or a " *
                "row-aligned vector; index matrix parameter `$(name(mean_arg))` explicitly")
            return (; expression=_sb_joint_mean_rows_expr(target, mean_arg, data), sources=())
        end
    elseif !(backing isa ExprColumn)
        error(
            "sbimpl: mean `$(name(mean_arg))` for joint outcome `$outcome` " *
            "is not backed by data or a model declaration")
    end

    # Validate every ordinary raw row-axis source reachable from this mean.
    # `kernel(...)` is intentionally opaque here: its grouped/ragged inputs may
    # live on several axes, and StanBlocks owns the returned cell shape. Named
    # references to another declaration are opaque for the same reason.
    source_lengths = Pair{Symbol,Int}[]
    if backing isa DataColumn
        push!(source_lengths, name(mean_arg) => length(parent(backing)))
    elseif backing isa ExprColumn && getf(backing) in ((~), assign)
        _, mean_rhs = getargs(backing, 2)
        if !(mean_rhs isa ExprColumn && getf(mean_rhs) === kernel)
            found = Tuple{Symbol,Int}[]
            _brm_collect_data_lengths!(found, mean_rhs)
            append!(source_lengths, (source => len for (source, len) in found))
        end
    end
    unique!(source_lengths)
    for (source, len) in source_lengths
        len == nobs || error(
            "sbimpl: mean `$(name(mean_arg))` for joint outcome `$outcome` " *
            "uses row-axis source `$source` with $len rows, but the aligned " *
            "outcomes have $nobs rows")
    end
    (; expression=_sb_scalar_expr(mean_arg, data),
       sources=Tuple(first.(source_lengths)))
end


# One row-collection lowering for both the ordinary and imputed joint family.
function _sb_emit_joint_rows!(stmts, key, data_key, n_key, expressions; stem=key)
    observed_cell = Symbol(stem, :_observed_cell)
    cells = ntuple(i -> Symbol(stem, :_mean_cell_, i), length(expressions))
    cell = Symbol(stem, :_mean_vector)
    raw_vector = Expr(:vect, cells...)
    # Tie the result's dimension to the ragged observation cell. The zero term
    # is algebraically inert; its symbolic size is what makes the collected
    # plate result a RaggedVector rather than a dense matrix.
    sized_mean_vector = Expr(:call, :+,
        Expr(:call, :.*, 0.0, observed_cell), raw_vector)
    cell_body = Expr(:block,
        Expr(:(=), cell, sized_mean_vector),
        cell)
    plate_call = Expr(:call, :plate,
        Expr(:parameters, Expr(:kw, :outer, Expr(:tuple, n_key))),
        data_key, expressions...)
    plate_do = Expr(:do, plate_call,
        Expr(:->, Expr(:tuple, observed_cell, cells...), cell_body))
    push!(stmts, Expr(:call, :~, key, plate_do))
    nothing
end

# `effect(...) ~ Distribution(...)` is metadata consumed by constructor prepasses;
# it deliberately emits no independent parameter or likelihood statement.
_sb_sampling!(_stmts, _data, _key, _lhs::ExprColumn{typeof(effect)}, _rhs;
              kwargs...) = nothing

_sb_sampling_backed!(stmts, data, key, backing::DataColumn, rhs; id_lookup, kwargs...) = begin
    data[key] = _brm_data_vec(key, parent(backing))
    _sb_likelihood!(stmts, key, rhs, data)
end

# The `kernel(...)` call declaring formula name `x` (`x ~ kernel(...)`, which
# `@plate for` also lowers to), or `nothing`. Its value is the collected
# per-subject cell result whether or not any kernel argument is a grouped
# linear predictor: a no-random-effects panel takes its subjects from the
# pre-grouped columns instead.
_sb_kernel_producer(_x) = nothing
_sb_kernel_producer(x::NamedColumn) = _sb_kernel_declaration(parent(x))
_sb_kernel_declaration(_decl) = nothing
_sb_kernel_declaration(decl::ExprColumn{typeof(~)}) = _sb_kernel_call(last(getargs(decl, 2)))
_sb_kernel_call(_rhs) = nothing
_sb_kernel_call(rhs::ExprColumn{typeof(kernel)}) = rhs

_sb_sampling_backed!(stmts, data, key, backing::MissingColumn, rhs;
                     id_lookup, obs_n=nothing, cv_groups=Set{Symbol}(),
                     centered_groups=Set{Symbol}(),
                     group_block_lookup=Dict(),
                     effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(),
                     mod::Module=@__MODULE__) = begin
    rhs_e = _as_expr_column(rhs)
    if !isnothing(rhs_e)
        f = getf(rhs_e)
        # A grouped hsgp uses its ordinary direct-term emitter even when
        # it is the entire formula. Only downstream blocks have this hook.
        if f !== hsgp && !isempty(group_block_lookup)
            block_info = _sb_find_group_block(f, rhs_e, group_block_lookup)
            if !isnothing(block_info)
                _sb_emit_group_block_term!(stmts, data, key, f, rhs_e, block_info)
                return
            end
        end
        _sb_claim_submodel!(stmts, data, key, f, rhs_e) !== nothing && return
        # Vector-valued parameter priors first: they need `data` (a multivariate
        # family's hyperparameters carry the declared size), so they cannot ride
        # the four-argument scalar seam below.
        _sb_emit_data_prior!(stmts, data, key, f, rhs_e) && return
        (_sb_emit_prior!(stmts, key, f, rhs_e) ||
         _sb_emit_custom_family_prior!(stmts, key, f, rhs_e)) &&
            (_sb_restricted_prior!(stmts[end]); return)
    end
    _sb_linear_predictor!(stmts, data, key, rhs; id_lookup, brmi_key=key, obs_n,
                          cv_groups, centered_groups, group_block_lookup,
                          effect_overrides, r2d2, mod)
end

_sb_sampling_backed!(stmts, data, key, backing, rhs; id_lookup, kwargs...) =
    error("sbimpl: unsupported LHS backing for `$key` ($(typeof(backing)))")

# Link-transformed LHS: `log(err) ~ 1 + d`, `logit(p) ~ 1 + x`, etc.
# Sample the linear predictor on the linked scale, then invert to recover the
# response through `inverse(getf(lhs))` — any link whose Julia
# `inverse` is a function with a Stan-known name (log/exp/logit/logistic/
# sqrt/square, ...) works; unknown links error at transpile time.
#
# Generic LHS-of-tilde call `f(NamedColumn) ~ rhs`: link-function path. `f`
# is treated as a link whose `InverseFunctions.inverse(f)` we can map to a
# Stan name. Per-`typeof(f)` overrides (`mi`, future `cens`/`trunc`, …) live
# as separate methods of `_sb_sampling!`, one per `ExprColumn{typeof(F)}`.
_sb_sampling!(stmts, data, key, lhs::ExprColumn, rhs; id_lookup=_sb_empty_id_lookup(), obs_n=nothing, cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(), group_block_lookup=Dict(), effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(), mod::Module=@__MODULE__) =
    _sb_sampling_through_link!(stmts, data, key, getf(lhs), only(getargs(lhs)), rhs;
                               id_lookup, obs_n, cv_groups, centered_groups,
                               group_block_lookup, effect_overrides, r2d2, mod)

_sb_sampling_through_link!(stmts, data, key, f, inner, rhs; kwargs...) =
    error("sbimpl: expected NamedColumn inside link `$f(...)`, got $(typeof(inner))")

function _sb_sampling_through_link!(stmts, data, key, f, inner::NamedColumn, rhs; id_lookup, obs_n=nothing, cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(), group_block_lookup=Dict(), effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(), mod::Module=@__MODULE__)
    inv_f = InverseFunctions.inverse(f)
    inner_name = name(inner)
    pre_name = _brm_lp_emitted_name(inner_name, f)
    _sb_linear_predictor!(stmts, data, pre_name, rhs; id_lookup, brmi_key=key,
                          obs_n, cv_groups, centered_groups, group_block_lookup,
                          effect_overrides, r2d2, mod)
    push!(stmts, :($inner_name = $(_sb_link_call(inv_f, pre_name))))
end

# `mi(y) ~ <family>(args...)` — response with missing values modelled
# jointly. The inner symbol stays as the merged response so other formulas
# can reference it (e.g. `loc2 = ... + b * y`). One method on the same
# `_sb_sampling!` dispatch surface.
_sb_sampling!(stmts, data, key, lhs::ExprColumn{typeof(mi)}, rhs; id_lookup=_sb_empty_id_lookup(), kwargs...) =
    _sb_emit_mi!(stmts, data, key, lhs, rhs)


_sb_missing_preproc(plan, observed_key, missing_key) = PreprocEntry(
    :missing_response,
    (; observed_indices=copy(plan.observed_indices), missing_indices=copy(plan.missing_indices),
       observed_key, missing_key, totals=plan.totals), plan.source, true)

# A completion's group totals on a replay read the same three data columns.
_sb_mi_replay_totals(::Nothing, _df) = nothing
_sb_mi_replay_totals(t, df) = (; group=(; name=t.group, values=_brm_df_column(df, t.group)),
    cells=(; name=t.cells, values=_brm_df_column(df, t.cells)),
    total=(; name=t.total, values=_brm_df_column(df, t.total)))
# What a frozen replay must keep: which missing entries are free and how the
# others are grouped (the residuals may change with the data).
_sb_mi_totals_layout(::Nothing) = nothing
_sb_mi_totals_layout(t) = (t.nfree, t.ends)

# A Stan family token as a value a higher-order family takes (`brm_group_residuals`).
function _sb_stan_family(name::Symbol)
    token = _brm_stan_token(name)
    token === nothing && error("sbimpl: internal: `$name` is no StanBlocks family token")
    token
end
_sb_stan_family(family) = family

# An inverse link uses the same builtin and operands as a call in a formula.
function _sb_link_call(f, predictor)
    name, operands = _sb_julia_stan_builtin(f, (predictor,))
    Expr(:call, something(name, nameof(f)), operands...)
end

# Inner-arg unwrap helpers shared by `_sb_predictor_term!` overloads (mo, me,
# s, t2, gp, hsgp, ar, mo1) and a few `mi`-style sites. Each step is a tiny dispatch
# pair so a wrong call shape errors with the wrapping function's name in the
# message rather than a generic `isa` failure.
_sb_named_inner(label::Symbol, x::NamedColumn) = x
_sb_named_inner(label::Symbol, x) =
    error("sbimpl: `$label(...)` expects a NamedColumn, got $(typeof(x))",
        _brm_inline_gather_hint(x))

_sb_data_backing(label::Symbol, n::Symbol, d::DataColumn) = parent(d)
_sb_data_backing(label::Symbol, n::Symbol, d) =
    error("sbimpl: `$label($n)` expects a raw data column, got $(typeof(d))")

_sb_inner_data(label::Symbol, x) = let inner = _sb_named_inner(label, x)
    (name(inner), _sb_data_backing(label, name(inner), parent(inner)))
end

_sb_real_vec(label::Symbol, n::Symbol, v::AbstractVector{<:Real}) = v
_sb_real_vec(label::Symbol, n::Symbol, v) =
    error("sbimpl: `$label($n)` expects numeric data, got $(typeof(v))")


# ---- linear predictor: emit `X_<name> = hcat(...); <name> ~ popefs(; X=X_<name>)` --

# Direct-summand routing, extensible for downstream terms. Built-in direct
# terms own their `_sb_emit_direct_expr!` (or gp/hsgp `_sb_predictor_term!`)
# emission; a downstream term joins by defining `_sb_is_direct_term` for its
# marker (plus its `_sb_predictor_term!` emit method — see the group-block
# branch of `_sb_emit_direct!`). Default is population-column treatment.
_sb_is_direct_term(f) = false
for _direct_builtin in (offset, mo1, s, t2, gp, hsgp, dar, rw, cdar, car)
    @eval _sb_is_direct_term(::typeof($_direct_builtin)) = true
end
_sb_classify_term!(t::ExprColumn, pop_terms, ran_terms, direct_terms) = begin
    f = getf(t)
    f === (|) && (push!(ran_terms, t); return)
    _sb_is_direct_term(f) && (push!(direct_terms, t); return)
    push!(pop_terms, t)
end
_sb_classify_term!(t, pop_terms, ran_terms, direct_terms) =
    isnothing(_sb_cat_levels(t)) ? push!(pop_terms, t) : push!(direct_terms, t)

function _sb_predictor_terms(rhs)
    pop, ran, direct = Any[], Any[], Any[]
    for t in _sb_terms(rhs)
        _sb_classify_term!(t, pop, ran, direct)
    end
    pop, ran, direct
end

# The raw terms still carry factor(...; cmc=false). Only the first lowered
# direct term bearing the chosen block name codes all its levels.
function _sb_direct_coding(rhs, direct, implicit_intercept)
    block = _brm_cellmeans_block(_brm_additive_terms(rhs); implicit_intercept)
    map(direct) do t
        cellmeans = t isa NamedColumn && name(t) === block
        cellmeans && (block = nothing)
        cellmeans
    end
end

# The shared design's column hook. A frozen re-emission (`resample_groups`)
# reuses each recorded transform fit and level set -- the
# `_sb_hsgp_fit_for_emission` rule -- so a replay frame with one subject, or
# with only some levels, rebuilds the fitted columns instead of refitting them.
# `factor(...)` terms never reach it: `_sb_terms` lowers them first.
_sb_population_columns(data) = (term; cellmeans::Bool=false) ->
    _brm_design_columns(term; cellmeans, fitted=(label, kind, raw_ref) -> begin
        entry = _sb_frozen_preproc_entry(data, label, kind, raw_ref)
        isnothing(entry) ? nothing : entry.const_
    end)

# Keep the original matrix as one data field. Its replay record checks the
# fitted width. A generated real matrix also permits an integer-valued input
# to keep its original integer meaning elsewhere in the model.
function _sb_matrix_operand!(data, ref::_BRMMatrixColumn)
    key = _sb_real_matrix_input!(data, ref.source, ref.width)
    _BRMMatrixColumn(key, ref.index, ref.width)
end

function _sb_real_matrix_input!(data, source, width)
    key = Symbol("brm_matrix_", source)
    rec = PreprocEntry(:matrix_predictor, width, source, false)
    frozen = _sb_frozen_preproc_entry(data, key, rec.kind, source)
    raw = _brm_check_matrix_width(data[source], source,
        frozen === nothing ? width : frozen.const_)
    recorded = get(data, _SB_PREPROC_KEY, nothing)
    records = recorded isa _SBPreprocContext ? recorded.recorded : recorded
    if haskey(data, key)
        records !== nothing && haskey(records, key) && records[key].kind === rec.kind ||
            throw(ArgumentError("matrix predictor `$source` collides with data field `$key`"))
    else
        data[key] = raw isa Matrix{Float64} ? raw : Matrix{Float64}(raw)
        _sb_record_preproc!(data, key, rec)
    end
    key
end

function _sb_shared_population_column!(data, column)
    isnothing(column.source) && return nothing
    p = column.preprocess
    if p !== nothing && p.kind === :matrix_column
        ref = _sb_matrix_operand!(data, p.const_)
        return :($(ref.source)[:, $(ref.index)])
    end
    if !isnothing(p)
        for dependency in p.dependencies
            _sb_shared_population_column!(data, dependency)
        end
        p.kind in _BRM_GENERATED_KINDS &&
            _sb_claim_generated_name!(data, column.label, p.kind, p.raw_ref)
        _sb_record_preproc!(data, column.label,
            PreprocEntry(p.kind, p.const_, p.raw_ref, false))
    end
    data[column.label] = column.values
    column.label
end

# What a population binding records of one emitted design column: its label,
# fitted transform and prior addresses, without the values (those are Stan
# data). The descriptor reads labels and categorical level metadata from it.
_sb_design_column_record(c) =
    (; label=c.label, source=c.source, effect_addresses=c.effect_addresses,
       effect_block=c.effect_block, preprocess=c.preprocess)

# The intercept column's row extent. The design's row source names its axis, but
# a raw categorical/string source never reaches Stan data — its emitted columns
# are the derived level indicators — so `num_elements(<raw>)` would not resolve
# (`slope ~ 1 + indication` with no other covariate). Every design column has the
# design's row count, so an emitted numeric column sizes the intercept instead,
# exactly as the legacy intercept tiers skip a string peer.
function _sb_shared_population_extent(data, design::_BRMPopulationDesign)
    source = design.row_source
    row_value = data[source]
    row_value isa Integer && !(row_value isa Bool) && return source
    if row_value isa AbstractMatrix
        index = findfirst(c -> c.source === source && c.preprocess !== nothing &&
            c.preprocess.kind === :matrix_column, design.columns)
        matrix = index === nothing ? source :
            _sb_matrix_operand!(data, design.columns[index].preprocess.const_).source
        return :(dims($matrix)[1])
    end
    _sb_probe_is_live_numeric(data, source) && return :(num_elements($source))
    for column in design.columns
        isnothing(column.source) || return :(num_elements($(column.label)))
    end
    error("sbimpl: internal: predictor `$(design.target)` has no numeric column " *
          "to size its intercept; row source `$source` is not numeric Stan data")
end

function _sb_shared_population_cols!(cols, data,
                                     design::_BRMPopulationDesign;
                                     intercept=nothing)
    for column in design.columns
        if isnothing(column.source)
            push!(cols, isnothing(intercept) ?
                :(rep_vector(1.0, $(_sb_shared_population_extent(data, design)))) :
                intercept)
        elseif column.preprocess !== nothing && column.preprocess.kind === :matrix_column
            push!(cols, _sb_matrix_operand!(data, column.preprocess.const_))
        else
            push!(cols, _sb_shared_population_column!(data, column))
        end
    end
    cols
end

# Direct factors and absorbed columns live outside the ordinary pop
# binding. A split design's prior selectors index the full formula order.
function _sb_record_predictor!(data, target, key, split, categorical=())
    if isnothing(split)
        _sb_record_binding!(data, target, :linear_predictor, key; categorical)
    else
        full_design = Tuple(_sb_design_column_record(c) for c in split.design.columns)
        _sb_record_binding!(data, target, :linear_predictor, key; categorical, full_design)
    end
end

function _sb_linear_predictor!(stmts, data, target::Symbol, rhs;
                                id_lookup=_sb_empty_id_lookup(),
                                brmi_key::Symbol=target,
                                obs_n::Union{Symbol,Nothing}=nothing,
                                cv_groups=Set{Symbol}(),
                                centered_groups=Set{Symbol}(),
                                group_block_lookup=Dict(),
                                effect_overrides=Dict{Symbol,Any}(), r2d2=_sb_empty_r2d2(),
                                mod::Module=@__MODULE__)
    s2z = get(get(data,_SB_S2Z_PLANS_KEY,Dict()),brmi_key,nothing)
    total = get(get(data,_SB_TOTAL_PLANS_KEY,Dict()),brmi_key,nothing)
    if !isnothing(total)
        _sb_record_predictor!(data, target, brmi_key, total)
        return _sb_emit_total!(stmts,data,target,total;mod)
    end
    pop_terms, ran_terms, direct_terms = _sb_predictor_terms(rhs)
    implicit_intercept = brmi_key in get(data, _SB_THRESHOLD_LOCATED_KEY, ())
    isempty(pop_terms) && isempty(ran_terms) && isempty(direct_terms) &&
        error("sbimpl: empty RHS for `$target` — no predictor terms")
    _sb_warn_implicit_integer_categoricals!(target, brmi_key, rhs)

    # Direct fixed-slope terms such as `offset(log(exposure))` may contribute
    # an expression rather than a named emitted column. Keep the summand
    # carrier expression-capable; sampled/direct submodels still push Symbols.
    summands = Any[]

    # Term-internal parameter priors are addressed per TERM, not per column, so
    # they ride down to the emitter that owns the term's submodel call rather
    # than being resolved into a per-column vector the way `pop` is.
    term_overrides = _sb_term_effect_overrides(effect_overrides, brmi_key)
    # A joint block-wide `sd(:, ID) ~ r2d2(...; include=...)` decomposition's
    # claim on THIS predictor's population columns and contrast blocks
    # (`_sb_ranef_r2d2_joint`); `nothing` for every unscoped predictor.
    joint_spec = get(r2d2.joint, brmi_key, nothing)

    if !isnothing(s2z)
        # The S2Z block owns the population design and its own grouping; the
        # predictor's other groupings and direct terms stay ordinary summands.
        push!(summands, _sb_emit_s2z!(stmts, data, target, s2z; mod))
        empty!(pop_terms)
        filter!(t -> !_s2z_owns_term(t, s2z.group), ran_terms)
    end

    if !isempty(pop_terms)
        col_exprs = Any[]
        # Preserve the established StanBlocks row-axis tiers for mixed
        # predictors. The common design owns the fitted columns, while this
        # backend-specific probe retains the exact physical data name used by
        # the historical intercept emission (including group-index and
        # structured-term axes).
        legacy_intercept = (isempty(ran_terms) && isempty(direct_terms)) ? nothing :
            _sb_predictor_col(1, data, stmts, pop_terms;
                obs_n, ran_terms, direct_terms, target, group_block_lookup,
                term_overrides)
        row_source = if isnothing(legacy_intercept)
            nothing
        else
            extent = legacy_intercept.args[3]
            extent isa Symbol ? extent : extent.args[2]
        end
        shared_design = _brm_population_design(
            target, Tuple(pop_terms), data, obs_n; row_source, implicit_intercept,
            population_columns=_sb_population_columns(data))
        if isnothing(shared_design)
            description_columns = _sb_population_records!(col_exprs, data, stmts, pop_terms;
                implicit_intercept, obs_n, ran_terms, direct_terms, target,
                group_block_lookup, term_overrides)
        else
            _sb_shared_population_cols!(col_exprs, data, shared_design;
                                        intercept=legacy_intercept)
        end
        if isempty(col_exprs)
            # Every population term degenerated to zero columns (e.g.
            # `0 + mo(c)` with single-level `c`): the design spans no
            # coefficients, so `X * beta` is identically 0. Contribute a scalar
            # 0.0 (mirrors mo1 K=1) rather than an empty `hcat()` — which
            # StanBlocks cannot type — and skip the popefs entirely. Keeps the
            # summand list non-empty so the assembler never emits `+()`.
            push!(summands, 0.0)
        else
            X_name = Symbol(:X_, target)
            pop_name = Symbol(:pop_, target)
            # Preserve the producer's already prepared design semantics for
            # reporting. Values stay in Stan data; metadata retains the fitted
            # transforms and column identities without rebuilding the design.
            design_columns=isnothing(shared_design) ? Tuple(description_columns) :
                Tuple(map(_sb_design_column_record, shared_design.columns))
            # A matrix term already has rank two, including at width one.
            has_matrix = any(c -> c isa _BRMMatrixColumn, col_exprs)
            matrix = if has_matrix
                reduce((a, b) -> :(append_col($a, $b)), _brm_design_operands(col_exprs))
            else
                Expr(:call, :hcat, col_exprs...)
            end
            push!(stmts, :($X_name = $matrix))
            overrides = _sb_pop_effect_overrides(effect_overrides, brmi_key)
            r2d2_spec = get(r2d2.overrides, brmi_key, nothing)
            scheme = if !isnothing(joint_spec)
                (;kind=:r2d2m2,spec=joint_spec)
            elseif !isnothing(r2d2_spec)
                (;kind=:r2d2,spec=r2d2_spec,names=r2d2.names[brmi_key])
            elseif !isnothing(get(get(data,_SB_HS_PLANS_KEY,Dict()),brmi_key,nothing))
                (;kind=:horseshoe,spec=data[_SB_HS_PLANS_KEY][brmi_key])
            else
                (;kind=:ordinary)
            end
            # A class block's coefficients are one matrix with a column per
            # non-reference class of its `CategoricalLogit` response.
            class_blocks = get(data, _SB_CLASS_BLOCKS_KEY, nothing)
            class_response = isnothing(class_blocks) ? nothing :
                get(class_blocks, brmi_key, nothing)
            classes = if isnothing(class_response)
                (;)
            else
                scheme.kind === :ordinary || error(
                    "sbimpl: response `$class_response`: a concise " *
                    "`CategoricalLogit(@brm(...))` class block takes one ordinary " *
                    "prior per coefficient (`effect($class_response, term) ~ law`); " *
                    "R2D2, Horseshoe and shared budgets over its coefficients are not built")
                count = _sb_class_count!(data, class_response)
                (; classes=(; response=class_response, count=count.name,
                    levels=count.levels))
            end
            _sb_record_binding!(data,pop_name,:population_effect,brmi_key;design_columns,
                prior_scheme=scheme,classes...)
            if !isnothing(class_response)
                push!(stmts, Expr(:call, :~, pop_name, _sb_class_population_call(
                    X_name, classes.classes.count, overrides, class_response)))
            elseif !isnothing(joint_spec) && joint_spec.n_shares > 0
                # Joint block-wide budget: the same `_popefs_normal` emission
                # as the whole-predictor form, indexing the block's ONE global
                # simplex and scaled by this predictor's margin reference.
                _sb_check_r2d2_variances(data, brmi_key, joint_spec, shared_design;
                                         joint=true)
                _sb_emit_r2d2_popefs!(stmts, data, brmi_key, X_name, pop_name,
                                      length(col_exprs), joint_spec, joint_spec,
                                      overrides; n_phi=joint_spec.n_phi)
            elseif !isnothing(r2d2_spec) && r2d2_spec.n_shares > 0
                _sb_check_r2d2_variances(data, brmi_key, r2d2_spec, shared_design)
                _sb_emit_r2d2_popefs!(stmts, data, brmi_key, X_name, pop_name,
                                      length(col_exprs), r2d2_spec,
                                      r2d2.names[brmi_key], overrides)
            elseif !isnothing(get(get(data, _SB_HS_PLANS_KEY, Dict()),
                    brmi_key, nothing))
                hs_spec = data[_SB_HS_PLANS_KEY][brmi_key]
                _sb_emit_horseshoe_popefs!(stmts, data, brmi_key, X_name, pop_name,
                    length(col_exprs), hs_spec, overrides; mod)
            elseif isnothing(overrides)
                push!(stmts, :($pop_name ~ popefs(; X=$X_name)))
            else
                length(overrides) == length(col_exprs) || error(
                    "sbimpl: internal effect-prior alignment error for `$brmi_key`: " *
                    "$(length(overrides)) priors for $(length(col_exprs)) columns")
                prior = _sb_population_prior_rhs(overrides; mod,
                    matrix_inputs=has_matrix ? data : nothing)
                call = Expr(:call, prior.model, Expr(:parameters,
                    Expr(:kw, :X, X_name),
                    (Expr(:kw, key, value) for (key, value) in pairs(prior.kwargs))...))
                push!(stmts, Expr(:call, :~, pop_name, call))
            end
            push!(summands, pop_name)
        end
    end

    cat_overrides = _sb_cat_effect_overrides(effect_overrides, brmi_key)
    cat_r2d2 = isnothing(joint_spec) ? Dict{Symbol,NamedTuple}() :
               joint_spec.cat_lookup
    coding = _sb_direct_coding(rhs, direct_terms, implicit_intercept)
    categorical = Tuple((; address=name(t), cellmeans)
        for (t, cellmeans) in zip(direct_terms, coding) if !isnothing(_sb_cat_levels(t)))
    _sb_record_predictor!(data, target, brmi_key, s2z, categorical)
    for (dt, cellmeans) in zip(direct_terms, coding)
        _sb_emit_direct!(stmts, data, target, dt, summands;
                         group_block_lookup, cat_overrides, cat_r2d2,
                         term_overrides, cellmeans, mod)
    end

    # A plain (un-`|ID|`'d) random effect under an `r2d2` decomposition IS the
    # residual: its scale is the derived `sqrt((1 - R2) * tau_bsv^2)` rather
    # than a sampled SD. `|ID|`'d terms get the same scale via the bucket
    # prepass, so this only reaches the plain path.
    r2d2_scale = haskey(r2d2.names, brmi_key) ?
        _sb_r2d2_resid_scale(r2d2.names[brmi_key]) : nothing
    _sb_emit_ranefs!(stmts, data, target, ran_terms, summands;
                     id_lookup, brmi_key, cv_groups, centered_groups, r2d2_scale,
                     term_overrides)

    if length(summands) == 1
        push!(stmts, :($target = $(only(summands))))
    else
        push!(stmts, :($target = $(Expr(:call, :+, summands...))))
    end
end

# ---- Tier-1 emission: fuse a pure-population Gaussian likelihood -----------
#
# Stan ships `normal_id_glm_lpdf(y | X, alpha, beta, sigma)`, whose gradient is
# written by hand against `X` and therefore never materialises the N-vector
# `X * beta` on the autodiff tape. BRM's ordinary emission builds that vector
# TWICE -- once as `pop_<lp>` (the submodel's return) and once as the linear
# predictor `<lp>` -- and both land in `transformed parameters`, i.e. on the
# gradient path. This post-pass rewrites the narrow case where the two are the
# same thing:
#
#   pop_mu ~ popefs(; X=X_mu)          =>  pop_mu ~ _popefs_coefs(; X=X_mu)
#   mu = pop_mu                            y ~ normal_id_glm(X_mu, 0.0, pop_mu, sigma)
#   y ~ normal(mu, sigma)                  mu = X_mu * pop_mu
#
# BOTH halves matter, and the second is not incidental: `mu` is now assigned
# AFTER the likelihood, so StanBlocks places it in `generated quantities`,
# off the gradient path entirely. The fused lpdf alone measures ~1.2x; the
# pair ~3.6x at N=2000, K=4. `alpha` is a literal `0.0` because BRM's design
# matrix already carries the intercept as a column of ones, so `beta_pop`
# covers every column and the parameter name `pop_<lp>_beta_pop` -- the
# `popcoefnames` public contract -- is untouched.
#
# This runs over the FINISHED statement list rather than inside
# `_sb_linear_predictor!` because the decisive guard ("`<lp>` is consumed by
# exactly one Gaussian likelihood and by nothing else in the model") is a
# whole-model property no per-formula emitter can see. Anything that misses
# even one guard falls through untouched, byte for byte.
_sb_mentions(::Any, ::Symbol) = false
_sb_mentions(e::Symbol, s::Symbol) = e === s
_sb_mentions(e::Expr, s::Symbol) = any(a -> _sb_mentions(a, s), e.args)

# Population submodel => its coefficient-returning sibling. The R2D2 popefs
# path routes through `_popefs_normal` too, but it emits extra statements that
# consume `pop_<lp>`, so the mention guards below decline it on their own.
const _SB_GLM_COEF_SUBMODEL = Dict{Symbol,Symbol}(
    :popefs => :_popefs_coefs, :_popefs_normal => :_popefs_normal_coefs)

function _sb_fuse_normal_id_glm!(stmts, data)
    n = length(stmts)
    # Statement INDICES mentioning `sym` anywhere in their AST. Deliberately
    # over-approximates (a kwarg NAME counts as a mention), which can only ever
    # decline a fusion, never license a wrong one.
    mentioning(sym) = findall(i -> _sb_mentions(stmts[i], sym), 1:n)
    plans = NamedTuple[]
    for i in 1:n
        st = stmts[i]
        # `y ~ normal(<lp>, <sigma>)` -- the plain two-arg Gaussian. Truncated,
        # censored, ordinal and every other family lower to a different Stan
        # name, so they cannot reach here.
        (st isa Expr && st.head === :call && length(st.args) == 3 &&
         st.args[1] === :~) || continue
        y, rhs = st.args[2], st.args[3]
        y isa Symbol || continue
        (rhs isa Expr && rhs.head === :call && length(rhs.args) == 3 &&
         rhs.args[1] === :normal) || continue
        lp, sigma = rhs.args[2], rhs.args[3]
        lp isa Symbol || continue
        # The response must be a materialised flat data vector of REALS, i.e.
        # something StanBlocks declares as `vector`. `mi(y)` leaves no data
        # entry, and a ragged/multi-column backing is a different Stan signature
        # entirely. The float check is not pedantry: an integer-valued Gaussian
        # response declares as `array[] int`, which plain `normal` accepts and
        # `normal_id_glm_lpdf` (whose `y` is a `vector`) rejects -- a program
        # `transpiles()` calls green and stanc calls ill-typed.
        yv = get(data, y, nothing)
        yv isa AbstractVector{<:AbstractFloat} || continue
        # `<lp>` must be produced by a single-summand assignment and consumed
        # by THIS likelihood -- nothing else in the model may read it. That is
        # what makes moving its assignment past the likelihood safe, and it is
        # also what rules out the LHS-link path (`log(Vc) ~ …` emits `log_Vc`,
        # which a following `Vc = exp(log_Vc)` reads) and every additive
        # random-effect or direct-term contribution.
        li = mentioning(lp)
        (length(li) == 2 && li[2] == i) || continue
        j = li[1]
        as = stmts[j]
        (as isa Expr && as.head === :(=) && as.args[1] === lp) || continue
        pop = as.args[2]
        pop isa Symbol || continue
        # ... and `pop_<lp>` in turn must come from one population submodel
        # call read only by that assignment.
        pj = mentioning(pop)
        (length(pj) == 2 && pj[2] == j) || continue
        k = pj[1]
        ps = stmts[k]
        (ps isa Expr && ps.head === :call && length(ps.args) == 3 &&
         ps.args[1] === :~ && ps.args[2] === pop) || continue
        call = ps.args[3]
        (call isa Expr && call.head === :call) || continue
        coef_f = get(_SB_GLM_COEF_SUBMODEL, call.args[1], nothing)
        isnothing(coef_f) && continue
        # The scale may be a scalar or an N-vector (a distributional-parameter
        # `log(sigma) ~ …`); both are valid `normal_id_glm` signatures. It must
        # not depend on the names we are about to move, though -- the mention
        # counts above tolerate a second occurrence inside this statement.
        (_sb_mentions(sigma, lp) || _sb_mentions(sigma, pop)) && continue
        # The design matrix must be a plain emitted name so it can be passed
        # positionally to the fused call.
        params = length(call.args) >= 2 ? call.args[2] : nothing
        (params isa Expr && params.head === :parameters) || continue
        X = nothing
        for kw in params.args
            (kw isa Expr && kw.head === :kw && kw.args[1] === :X) || continue
            X = kw.args[2]
        end
        X isa Symbol || continue
        push!(plans, (; k, j, i, pop, lp, X, y, sigma,
                      call=Expr(:call, coef_f, call.args[2:end]...)))
    end
    isempty(plans) && return stmts

    rewrite = Dict{Int,Any}()
    tail = Dict{Int,Any}()
    drop = Set{Int}()
    for p in plans
        rewrite[p.k] = Expr(:call, :~, p.pop, p.call)
        push!(drop, p.j)
        rewrite[p.i] = Expr(:call, :~, p.y,
                            Expr(:call, :normal_id_glm, p.X, 0.0, p.pop, p.sigma))
        # Re-emitted AFTER the likelihood => `generated quantities`.
        tail[p.i] = Expr(:(=), p.lp, Expr(:call, :*, p.X, p.pop))
    end
    out = Any[]
    for i in 1:n
        i in drop && continue
        push!(out, get(rewrite, i, stmts[i]))
        haskey(tail, i) && push!(out, tail[i])
    end
    empty!(stmts)
    append!(stmts, out)
    stmts
end

# ---- consumer helper: name the `beta_pop` columns -------------------------
#
# Only a population formula owns `beta_pop` columns. `linear_predictor_op`
# also answers for every other named `~`/`=` binding, and the emitter claims
# those before `_sb_linear_predictor!`: declared parameters (`log_F ~
# Normal(0, 0.5)`), assignments and observations by their semantic role, and a
# submodel supplying the entire right-hand side through its hook. Inspect
# methods with the argument types the two back ends supply. Calling either
# hook here would run the user's emitter and write data just to ask for a name.
_popcoef_submodel(_) = false
function _popcoef_submodel(@nospecialize(rhs::ExprColumn))
    f = getf(rhs)
    f === kernel || f isa BRMComponent ||
        which(_sb_submodel_rhs!, Tuple{Vector{Any},Dict{Symbol,Any},Symbol,
                                       Core.Typeof(f),typeof(rhs)}) !==
            which(_sb_submodel_rhs!, Tuple{Any,Any,Any,Any,Any}) ||
        which(_rk_submodel_rhs!, Tuple{Vector{Expr},Vector{Expr},Dict{Symbol,Any},
                                       Vector{Pair{Symbol,Any}},Symbol,Core.Typeof(f),typeof(rhs)}) !==
            which(_rk_submodel_rhs!, Tuple{Any,Any,Any,Any,Any,Any,Any})
end

# A lone group term is a predictor with an empty population design. Inspect
# the declaration methods without asking for the block dimensions. For a
# grouped hsgp the basis size can still be an unresolved constant here.
_sb_group_block_rhs(_) = false
_sb_group_block_rhs(rhs::ExprColumn{typeof(hsgp)}) = haskey(getkwargs(rhs), :by)
function _sb_group_block_rhs(@nospecialize(rhs::ExprColumn))
    F = Core.Typeof(getf(rhs))
    which(_sb_term_group_block, Tuple{F}) !== which(_sb_term_group_block, Tuple{Any}) ||
        which(_sb_term_group_block, Tuple{F,typeof(rhs)}) !== which(_sb_term_group_block, Tuple{Any,Any})
end

"""
    popcoefnames(brmi::BRMI, lhs::Symbol) -> Union{Vector{Symbol}, Nothing}
    popcoefnames(brmi::BRMI, entry) -> Union{Vector{Symbol}, Nothing}

Ordered labels of the population-level `beta_pop` coefficient columns for
linear predictor `lhs`, as emitted by the sbimpl backend (`SBBRMI`). The
k-th returned symbol labels the parameter column `pop_<lhs>_beta_pop.k`
1:1, so a consumer can turn raw `pop_<lhs>_beta_pop.N` posterior columns
into human-readable names without re-parsing the formula.

Only terms that sbimpl folds into the `popefs` design matrix appear, in
formula (left-to-right) order:

- the intercept `1` is INCLUDED (labelled `:Intercept`), at its formula
  position — conventionally first, `1 + …`; there is NO separate
  `pop_<lhs>_Intercept` parameter;
- plain continuous (`Real`, non-integer) predictors — one column each,
  labelled by the column name;
- single-`beta` wrapped terms (`mo`, `me`, `protect`,
  `log(x)`, `x^2`, …) — one column each, labelled by the emitted design key;
- a bare string column — one indicator per fitted contrast or cell mean,
  such as `:g_lvl_2`. An ordinal response's thresholds supply the intercept,
  so `eta ~ 0 + g` uses K−1 contrasts when `eta` is its location predictor;
- an interaction `a & b` — one label per column the formula allocates.
  With three text levels, `w ~ 1 + x + x & factor(g)` gives `:Intercept`,
  `:x`, `:int_x_x_g_lvl_2` and `:int_x_x_g_lvl_3`. Both
  `effect(w, x & g) ~ Normal(0, 2)` and
  `effect(w, x & g) .~ Normal.(0, scales)` address the last two columns.

EXCLUDED — emitted as their OWN parameters, NOT `beta_pop`, so they never
appear in `pop_<lhs>_beta_pop`:

- integer- or `CategoricalVector`-typed bare predictors → `cat_<lhs>_<name>`
  (K−1 treatment contrasts; K cell means for the first categorical term of a
  predictor without an intercept);
- `offset(x)` → `x` itself, with fixed coefficient one;
- `mo1(c)` → `mo1_<c>`; `s(x)` and `t2(x,z)` → their own fixed/range
  coefficients and smoothing scales;
- explicit-coefficient `coef * a` (own scalar);
- random-effects blocks `(… | g)` → per-group ranef parameters.

This query uses the `constant(...)` values bound in the `BRMI` and evaluates
data-only column assignments. For example, `diet = copy(code)` followed by
`mu ~ 1 + mo(diet)` gives `[:Intercept, :mo_diet]`. An integer column
computed this way has its own categorical block just like a supplied one.
Assignments that read a sampled parameter remain model expressions.
For a fitted model use the descriptor's recorded labels or
`brm_population_effect_draws` on RK to retain the fit's values and order.

Returns `Symbol[]` when a predictor has no population columns, as in
`loc ~ (1 | g)` or `mu ~ hsgp(t; by=g)`. Returns `nothing` for an unknown
name, a declared parameter
(`lhs ~ Normal(0, 1)`), an assignment (`lhs = …`), an observation or a
submodel that supplies the entire right-hand side. This includes `kernel(...)`
and calls for which a package defines a submodel method.

`linear_predictors` lists declared parameters and submodels too. Each entry
can be passed directly to `popcoefnames`, so a scan needs no filtering.
`Dict(lp.name => popcoefnames(brmi, lp) for lp in linear_predictors(brmi))`.

These are the labels the `effect(lhs, label) ~ Normal(...)` prior address
resolves against — with ONE addition that is deliberately not listed here,
because it is not a `beta_pop` column: a categorical / integer-coded
predictor (bare, or wrapped in `factor(...)`) is addressable by its COLUMN
name, which sets one shared Normal prior over its K-1 treatment contrasts
(`cat_<lhs>_<c>_beta`). A predictor without an intercept codes its first
categorical term by K cell means instead; the column name then covers all K,
and each is also addressable on its own as `<c>_lvl_<k>` (`k` = the level's
position in the fitted level order). Everything else in the EXCLUDED list above
still owns parameters no `effect(...)` address reaches.

A numeric matrix `X` contributes one coefficient per column in input order.
The labels are `X_col_1`, `X_col_2`, … . The address `effect(lhs, X)` reaches
all of them, and `effect(lhs, X_col_2)` refines the second one.

An interaction term is also addressable WHOLE, the way the formula spells
it: `effect(lhs, a & b)` sets one shared Normal prior over every `beta_pop`
column the term emits, in either operand order; a direct `int_…` label
address refines it on that column alone.
"""
function popcoefnames(brmi::BRMI, lhs::Symbol)
    op = _sb_population_formula(brmi, lhs)
    isnothing(op) && return nothing
    _sb_group_block_rhs(last(getargs(op, 2))) && return Symbol[]
    _sb_popcoefnames(_brm_coefficient_formula(brmi), lhs)
end
popcoefnames(brmi::BRMI, lp::_LinearPredictorEntry) = popcoefnames(brmi, lp.name)

# With no plan, bind the columns exactly as both backends do. Internal
# callers that already prepared a formula pass it straight to the layout.
Base.@nospecializeinfer function _brm_coefficient_formula(@nospecialize(brmi::BRMI);
        prefix="popcoefnames", kwargs...)
    resolved, _ = _brm_resolve_constants(brmi; prefix, kwargs...)
    first(_brm_resolve_data_assignments(resolved; prefix))
end

Base.@nospecializeinfer function _sb_population_formula(@nospecialize(brmi::BRMI),
        lhs::Symbol; fitted=nothing)
    op = linear_predictor_op(brmi, lhs)
    isnothing(op) && return nothing
    _brm_operation_role(op) === :predictor || return nothing
    left, rhs = getargs(op, 2)
    if !isnothing(fitted)
        # A hook may decline a call. Its replay record or the emitted
        # predictor binding tells us which path the fit actually took.
        haskey(fitted.preproc, _sb_submodel_hook_key(lhs)) && return nothing
        emitted = _brm_lp_emitted_name(lhs, first(_peel_lp_lhs(left)))
        haskey(get(fitted.bindings, emitted, (;)), :categorical) && return op
    end
    _popcoef_submodel(rhs) ? nothing : op
end

_sb_population_names(brmi; fitted=nothing) = Symbol[x.name for x in linear_predictors(brmi)
    if !isnothing(_sb_population_formula(brmi, x.name; fitted))]

Base.@nospecializeinfer function _sb_coefficient_layout(@nospecialize(brmi::BRMI),
        lhs::Symbol; frozen_preproc=nothing)
    op = _sb_population_formula(brmi, lhs)
    isnothing(op) && return nothing
    left, rhs = getargs(op, 2)
    _sb_group_block_rhs(rhs) && return (; columns=(), cats=())
    emitted = _brm_lp_emitted_name(lhs, first(_peel_lp_lhs(left)))
    implicit_intercept = lhs in _brm_threshold_located_predictors(brmi)
    scratch = _sb_label_scratch(frozen_preproc)
    pop, _, direct = _sb_predictor_terms(rhs)
    columns = _sb_population_records!(Any[], scratch, Any[], pop; implicit_intercept, naming=lhs)
    coding = _sb_direct_coding(rhs, direct, implicit_intercept)
    cats = NamedTuple[]
    for (term, cellmeans) in zip(direct, coding)
        raw = _sb_cat_levels(term)
        isnothing(raw) && continue
        address = name(term)
        ref = _sb_factor_replay_ref(raw, address)
        frozen = _sb_frozen_preproc_entry(scratch, Symbol(address, :_idx), :factor, ref)
        levels = isnothing(frozen) ? _sb_replayed_cat_levels(rhs, term) : frozen.const_
        push!(cats, _sb_categorical_block(emitted, address, cellmeans, levels))
    end
    (; columns, cats)
end

_sb_categorical_block(lp, address, cellmeans, levels) =
    (; address, emitted=_sb_cat_block_name(lp, address), cellmeans,
       n_levels=length(levels), levels)

# No row count is needed to name an intercept. Other terms use the same
# column builders as emission, including when a structured term such as mo
# keeps the whole predictor out of the simple population design.
function _sb_population_records!(cols, data, stmts, terms;
                                 implicit_intercept, naming=nothing, kwargs...)
    records = NamedTuple[]
    flags = _brm_cellmeans_term_flags(Tuple(terms); implicit_intercept)
    for (t, cellmeans) in zip(terms, flags)
        try
            if !isnothing(naming) && t isa Integer
                push!(records, _sb_design_column_record(_brm_population_column(t)))
                continue
            end
            if _brm_numeric_matrix_term(t) ||
               (t isa NamedColumn && parent(t) isa DataColumn &&
                _brm_is_string_categorical_data(parent(parent(t)))) ||
               (_brm_is_product(t) && !_sb_term_refs_mi(t))
                coded = _sb_population_columns(data)(t; cellmeans)
                if !isnothing(coded)
                    for c in coded
                        if isnothing(naming)
                            push!(cols, _brm_numeric_matrix_term(t) ?
                                _sb_matrix_operand!(data, c.preprocess.const_) :
                                _sb_shared_population_column!(data, c))
                        end
                        push!(records, _sb_design_column_record(c))
                    end
                    continue
                end
            end
            start = length(cols) + 1
            _sb_pop_cols!(cols, t, data, stmts, terms; kwargs...)
            for i in start:length(cols)
                label = _sb_pop_column_label(t, cols[i])
                # A completed covariate is a Stan expression, so its product
                # has no data design from which to read the whole-term key.
                args = _brm_is_product(t) ? getargs(t) : ()
                block = length(args) == 2 && all(a -> a isa NamedColumn, args) ?
                    _brm_interaction_key(name(args[1]), name(args[2])) : label
                addresses = block === label ? (label,) : (label, block)
                push!(records, (; label, source=t === 1 ? nothing : _brm_raw_column(t),
                    effect_addresses=addresses, effect_block=block, preprocess=nothing, term=t))
            end
        catch err
            isnothing(naming) && rethrow()
            error("popcoefnames: cannot resolve the `beta_pop` column(s) for term ",
                  "`$(_popcoef_show(t))` in predictor `$naming`: ", sprint(showerror, err))
        end
    end
    records
end

_brm_column_labels(columns) = Symbol[c.label for c in columns]
_sb_layout_labels(layout) = isnothing(layout) ? nothing : _brm_column_labels(layout.columns)
_sb_layout_cats(layout) = isnothing(layout) ? nothing : layout.cats

Base.@nospecializeinfer function _sb_popcoefnames(@nospecialize(brmi::BRMI),
        lhs::Symbol; frozen_preproc=nothing)
    _sb_layout_labels(_sb_coefficient_layout(brmi, lhs; frozen_preproc))
end

# The public label of one `beta_pop` column `col` that population term `t`
# emitted. `popcoefnames` and the emitter's design record (the `design_columns`
# of the `pop_<lp>` binding, which the descriptor exposes as `labels`) both
# take it from here, so the two cannot disagree. Non-intercept columns are
# Symbol references and label themselves; a stray Expr (only the intercept
# probe emits one) maps back to `:Intercept`. An `interval_censored` column
# takes its inner column's name. The public labels `mo_c` and `ar_t` stay
# the same even when the carrier includes the predictor's name.
_sb_pop_column_label(t, col) = col isa Symbol ? col : :Intercept
_sb_pop_column_label(t::ExprColumn, col) = _sb_pop_column_label(getf(t), t, col)
_sb_pop_column_label(::Any, t, col) = col isa Symbol ? col : :Intercept
_sb_pop_column_label(::typeof(interval_censored), t, col) =
    name(_sb_named_inner(:interval_censored, only(getargs(t))))
_sb_pop_column_label(::typeof(mo), t, col) = _brm_term_label(mo, t)
_sb_pop_column_label(::typeof(ar), t, col) =
    Symbol(:ar_, name(_sb_named_inner(:ar, only(getargs(t)))))

# A categorical block owns coefficients outside beta_pop.
_sb_cat_block_name(lp::Symbol, term::Symbol) = Symbol(:cat_, lp, :_, term)

_sb_cat_entries(brmi::BRMI, lhs::Symbol) =
    _sb_layout_cats(_sb_coefficient_layout(_brm_coefficient_formula(brmi), lhs))

# The levels of the categorical term `t` of the formula `rhs`. A releveled factor
# carries its fitted ones. RKBRMI's frozen replay codes any other term as the
# shared design does, by the fit's levels.
function _sb_replayed_cat_levels(rhs, t)
    raw = _sb_cat_levels(t)
    (raw isa _SBLeveledVector || isnothing(_brm_frozen_replay())) && return _brm_fit_levels(raw)
    for term in _brm_additive_terms(rhs)
        _brm_categorical_term_block(term) === name(t) || continue
        columns = _brm_population_columns(term; cellmeans=true)
        isnothing(columns) || isempty(columns) ||
            return first(columns).preprocess.const_.levels
    end
    _brm_fit_levels(raw)
end

# Per-level addresses of a predictor's cell-mean block: `<c>_lvl_<k>` ->
# `(emitted block, k)`, `k` the level's position in the frozen level order.
# Empty when every categorical term of `lhs` is treatment-coded.
function _sb_cat_level_address_map(entries)
    out = Dict{Symbol,Tuple{Symbol,Int}}()
    for e in entries
        e.cellmeans || continue
        for level in 1:e.n_levels
            out[_brm_cellmeans_level_address(e.address, level)] = (e.emitted, level)
        end
    end
    out
end

# `factor(c; ref=k)` is re-encoded at term-collection time into a synthetic
# `c__ref_k` NamedColumn (`c__ref_<level>` for a string level; see
# `_sb_collect_terms_expr!(::typeof(factor), ...)`), and that synthetic name is
# what reaches the emitted `cat_<lp>_c__ref_k_beta`.
# Requiring the user to spell the internal suffix would leak an implementation
# detail into a public prior address, so BOTH the emitted name and the column
# the formula names resolve onto the same block.
const _SB_REF_SUFFIX = r"__ref_.+$"
function _sb_cat_addresses(emitted::Symbol)
    s = String(emitted)
    m = match(_SB_REF_SUFFIX, s)
    isnothing(m) && return (emitted,)
    (emitted, Symbol(s[1:prevind(s, m.offset)]))
end

# address Symbol -> emitted `cat_<lp>_<name>` term name, for one linear predictor.
# An address that would name two different blocks (only reachable by writing
# both `factor(c)` and `factor(c; ref=k)` in one predictor) is dropped rather
# than silently resolving to the first, so `effect(...)` fails loudly instead.
# ---- term-parameter prior resolution ---------------------------------------
#
# `term_priors` yields statements addressed by TERM KEY — `Symbol("s(age)")`,
# the term as the formula spells it. Resolution walks each linear predictor's
# own terms, keys them the SAME way, and hands the winning statement to the
# emitter as a per-predictor `Dict{Symbol,Any}`, exactly like `cat_overrides`.
# `_brm_prepared_term_key` builds the key.

# ---- hyper-predictor statements -------------------------------------------
#
# `log(length_scale(...)) ~ <formula>` and `log(sd(...)) ~ <formula>` predict
# a GP/HSGP term's hyperparameters from a linear + random-effect formula
# instead of sampling them. The macro normalises the LHS onto the prior
# address vectors; every semantic refusal lives here, where the term context
# exists. Validated plans ride the `data` side-channel (`_SB_HYPER_PLANS_KEY`)
# to the owning term's emitter, which lowers them; `_sb_emit_expr!(~)` skips
# them as statements.
_sb_hyper_plans(data) = get(data, _SB_HYPER_PLANS_KEY, ())

function _sb_hyper_plans_for(data, target, term_key)
    plans = _sb_hyper_plans(data)
    isempty(plans) && return ()
    filter(p -> p.lp === target && p.term_key === term_key, plans)
end

_sb_hyper_class(::Val{:term_length_scale}) = :length_scale
_sb_hyper_class(::Val{:term_sd}) = :sd

function _sb_hyper_spelling(hyper, lp, term_key)
    lpstr = lp === _EFFECT_COLON ? ":" : string(lp)
    "$hyper($lpstr, $term_key)"
end

# A hyper-predictor can have a random intercept for the term's own
# `by=` column. Each predictor has a separate block. Write population
# slopes outside `(1 | group)`.
function _sb_hyper_ranef_group(t, spelling, term_key, kw; prefix="sbimpl")
    args = getargs(t)
    length(args) in (2, 3) || error(
        "$prefix: hyper-predictor `$spelling` — grouped term `$(repr(t))` " *
        "does not have the expected `(effects | group)` shape")
    length(args) == 3 && error(
        "$prefix: hyper-predictor `$spelling` — shared `|ID|` blocks are " *
        "not supported; hyper random effects use plain `(1 | group)`")
    first(args) == 1 || error(
        "$prefix: hyper-predictor `$spelling` — hyper random-effect " *
        "effects must be exactly `1`; write population slopes outside `|`")
    raw_group = last(args)
    (raw_group isa NamedColumn && parent(raw_group) isa DataColumn) || error(
        "$prefix: hyper-predictor `$spelling` — hyper random-effect group " *
        "must be one raw data column; `gr(...)` is not supported, use a " *
        "bare grouping column")
    by = get(kw, :by, nothing)
    isnothing(by) && error(
        "$prefix: hyper-predictor `$spelling` puts a random effect over " *
        "`$(name(raw_group))`, but `$term_key` is used without grouping; " *
        "hyper random effects need a grouped term (`by=...`) — without " *
        "grouping write a population-only hyper-predictor")
    by isa NamedColumn || error(
        "$prefix: hyper-predictor `$spelling` — hyper-predictors need a " *
        "plain `by=<column>` grouping")
    name(by) === name(raw_group) || error(
        "$prefix: hyper-predictor `$spelling` puts its random effect over " *
        "`$(name(raw_group))`, but `$term_key` groups by `$(name(by))`; " *
        "the two must match — one hyper-predictor level per term group")
    name(raw_group)
end

Base.@nospecializeinfer function _sb_collect_hyper_plans(@nospecialize(brmi::BRMI); prefix="sbimpl")
    lps = [p.name for p in linear_predictors(brmi)]
    plans = Any[]
    priors = Any[]
    for (key, op_nc) in pairs(brmi.operations)
        op = _named_op(op_nc)
        isnothing(op) && continue
        matched = _hyper_predictor_statement(op)
        isnothing(matched) && continue
        address, rhs = matched
        if length(address) == 5
            push!(priors, matched)
            continue
        end
        class, term_key = address[1], address[2]
        isempty(last(_brm_split_term_key(term_key))) || error(
            "$prefix: keyword-qualified term addresses (`$term_key`) are not " *
            "supported in hyper-predictor statements; address the term by its axes")
        addr_lp = length(address) >= 3 ? address[3] : _EFFECT_COLON
        hyper = _sb_hyper_class(Val(class))
        spelling = _sb_hyper_spelling(hyper, addr_lp, term_key)
        # Resolve the addressed linear predictor, mirroring
        # `_brm_resolve_term_priors`: an explicit predictor restricts the
        # search, `:` searches every predictor carrying the term.
        candidates = addr_lp === _EFFECT_COLON ? lps : [addr_lp]
        reached = [(lp, get(_brm_term_address_map(brmi, lp), term_key, []))
                   for lp in candidates]
        reached = filter(pair -> !isempty(last(pair)), reached)
        if isempty(reached)
            location = addr_lp === _EFFECT_COLON ? "any linear predictor" :
                "`$addr_lp`"
            error("$prefix: `$spelling` matches no `$term_key` term in $location")
        end
        if addr_lp === _EFFECT_COLON && length(reached) > 1
            found = join(("`$lp`" for (lp, _) in reached), ", ")
            named = join(("`log($(_sb_hyper_spelling(hyper, lp, term_key))) ~ …`"
                          for (lp, _) in reached), " or ")
            error("$prefix: `log($spelling) ~ …` is ambiguous — names no linear " *
                  "predictor and `$term_key` appears in $found. Name the " *
                  "predictor whose term it predicts: $named")
        end
        lp, terms = only(reached)
        length(terms) == 1 || error(
            "$prefix: `$spelling` is ambiguous — `$lp` carries " *
            "$(length(terms)) terms spelled `$term_key`")
        term = only(terms)
        # The addressed term must own the addressed slot. `length_scale`
        # exists only on `gp`/`hsgp`, so anything else fails here first.
        component = length(address) >= 4 ? address[4] : nothing
        slots = filter(s -> s.class === class && s.component === component,
                       _brm_term_prior_slots(term))
        isempty(slots) && error(
            "$prefix: `$spelling` — `$(nameof(getf(term)))` has no " *
            "$(_brm_term_prior_class(Val(class))) to predict")
        f = getf(term)
        if f === gp
            error("$prefix: `$spelling` predicts a `gp(...)` hyperparameter, " *
                  "which is not supported; use `hsgp(...)`")
        elseif f !== hsgp
            error("$prefix: `$spelling` — hyper-predictors support only " *
                  "`hsgp(...)` terms, got `$(nameof(f))`")
        end
        kw = getkwargs(term)
        _brm_gp_cov(kw, :hsgp) === :periodic && error(
            "$prefix: `$spelling` — hyper-predictors do not support " *
            "`hsgp(...; cov=:periodic)`")
        _brm_gp_iso(kw, :hsgp) || error(
            "$prefix: `$spelling` — hyper-predictors need one length scale " *
            "per group (`iso=true`); anisotropic `iso=false` is not supported")
        # A distribution RHS confuses a hyper-predictor with a term prior.
        # Point back at the prior spelling, which drops `log(...)`.
        rhs isa ExprColumn && getf(rhs) isa Type && error(
            "$prefix: hyper-predictor `$spelling` needs a predictor formula " *
            "RHS such as `1 + (1 | g)`; got a distribution. To set a fixed " *
            "prior on the sampled hyperparameter, drop `log(...)`: " *
            "`$spelling ~ LogNormal(0, 1)`")
        intercept = false
        ranefs = Symbol[]
        slopes = Symbol[]
        for t in _brm_additive_terms(rhs)
            if t isa Integer
                t == 1 || error(
                    "$prefix: hyper-predictor `$spelling` — `~ $t` is not " *
                    "a hyper-predictor formula; use `1` and `(1 | group)` terms")
                intercept = true
            elseif t isa NamedColumn && parent(t) isa DataColumn
                by = get(kw, :by, nothing)
                by isa NamedColumn && parent(by) isa DataColumn || error(
                    "$prefix: a slope in `$spelling` needs a grouped HSGP with `by=group`")
                name(t) in slopes && error("$prefix: repeated slope `$(name(t))` in `$spelling`")
                push!(slopes, name(t))
            elseif t isa ExprColumn && getf(t) === (|)
                push!(ranefs, _sb_hyper_ranef_group(t, spelling, term_key, kw;
                                                   prefix))
            elseif t isa ExprColumn && getf(t) === doublepipe
                error("$prefix: hyper-predictor `$spelling` uses uncorrelated " *
                      "`||`; hyper random effects use `|`")
            elseif t isa ExprColumn && (getf(t) === s || getf(t) === t2)
                error("$prefix: hyper-predictor `$spelling` cannot use a " *
                      "smooth term; use an intercept, group-level columns and " *
                      "`(1 | group)` over the term's grouping")
            else
                error("$prefix: hyper-predictor `$spelling` cannot use `$t`; " *
                      "use `1`, a raw column constant within groups, or `(1 | group)`")
            end
        end
        (intercept || !isempty(ranefs) || !isempty(slopes)) || error(
            "$prefix: hyper-predictor `$spelling` needs at least an " *
            "intercept `1`, a population slope or a random effect `(1 | group)`")
        length(unique(ranefs)) == length(ranefs) || error(
            "$prefix: hyper-predictor `$spelling` repeats a random-effect " *
            "grouping; each group may appear once")
        push!(plans, (; key, lp, term_key, term, hyper, spelling, intercept,
                      ranefs, slopes=Tuple(slopes), slope_priors=Dict{Symbol,Any}(),
                      sd_prior=nothing))
    end
    seen = Set()
    for p in plans
        k = (p.lp, p.term_key, p.hyper)
        k in seen && error(
            "$prefix: duplicate hyper-predictor `$(p.spelling)` — one " *
            "hyper-predictor statement per (predictor, term, hyperparameter)")
        push!(seen, k)
    end
    for (address, law) in priors
        class, term_key, target, head, column = address
        hyper = _sb_hyper_class(Val(class))
        label = "$head($(_sb_hyper_spelling(hyper, target, term_key)), $column)"
        matches = findall(p -> p.hyper === hyper && p.term_key === term_key &&
            (target === _EFFECT_COLON || p.lp === target), plans)
        length(matches) == 1 || error(
            "$prefix: `$label` matches $(length(matches)) hyper-predictors; name exactly one")
        i = only(matches)
        p = plans[i]
        law isa ExprColumn || error("$prefix: `$label` needs a scalar prior law")
        if head === :effect
            column in p.slopes || error("$prefix: `$label` names no population slope")
            haskey(p.slope_priors, column) && error("$prefix: duplicate prior `$label`")
            p.slope_priors[column] = law
        else
            column in p.ranefs || error("$prefix: `$label` names no random intercept")
            p.sd_prior === nothing || error("$prefix: duplicate prior `$label`")
            plans[i] = merge(p, (; sd_prior=law))
        end
    end
    Tuple(plans)
end

function _sb_hyper_plan_for(plans, hyper)
    i = findfirst(p -> p.hyper === hyper, plans)
    isnothing(i) ? nothing : plans[i]
end

# ---- hyper-predictor lowering (B2) ------------------------------------------
#
# A validated plan replaces its hyper's shared sampled scalar with per-group
# predictions from the hyper linear predictor. Grouped terms lower through a
# generated submodel (the per-group loop is structural); ungrouped terms
# merge four statements onto today's submodel (one scalar, no structure
# change). In both cases an explicit `length_scale`/`sd` prior statement
# retargets from the sampled scalar to the hyper-LP intercept; a model with
# no plans keeps today's code path byte for byte.
#
# Defaults (flagged: the adopted decision names today's LogNormal(0,1) as the
# reference; on the log scale that is Normal(0,1), which is what an
# intercept-only hyper-LP must carry to reproduce today's predictive prior
# exactly — a literal LogNormal intercept would constrain it positive):
# intercept ~ Normal(0,1), ranef SD ~ half-Normal(0,1), NCP deviations.
# The per-group loop lives in the `@stanonly brm_hsgp_by_hyper_sqrt_spd`
# deffun (`@slic` bodies cannot contain control flow). The slope inputs are
# fitted in the same level order as the rows of the basis-weight matrix.
function _sb_hyper_names(hyper)
    hyper === :length_scale && return (; beta=:beta0_rho, sd=:sd_rho,
        z=:z_rho, r=:r_rho, eta=:eta_rho, sampled=:rho_iso)
    hyper === :sd && return (; beta=:beta0_sigma, sd=:sd_sigma, z=:z_sigma,
        r=:r_sigma, eta=:eta_sigma, sampled=:sigma)
    error("sbimpl: internal error — unknown hyper `$hyper`")
end

_sb_hyper_slope(hyper, column) = Symbol(:beta_, hyper === :sd ? :sigma : :rho, :_, column)
_sb_hyper_column(column) = Symbol(:hyper_value_, column)

function _sb_hyper_inputs!(data, plans, stem, group, idx_key)
    inputs = Pair{Symbol,Symbol}[]
    columns = _brm_hyper_columns(plans)
    isempty(columns) && return inputs
    (; idx, levels) = _sb_hsgp_projection_group(data, (; idx_key))
    for column in columns
        values = _brm_hyper_level_values(column, data[column], group, levels, idx)
        input = _sb_hyper_column(column)
        key = Symbol(stem, :_, input)
        haskey(data, key) && error("sbimpl: hyper-predictor input `$key` is already in use")
        data[key] = values
        _sb_record_preproc!(data, key, PreprocEntry(:hsgp_level_value,
            (; group, idx_key, levels, values), column, false))
        push!(inputs, input => key)
    end
    inputs
end

function _sb_hyper_prior_stmt(lhs, prior, plan; positive)
    spec = (; expression=prior, family=getf(prior), arguments=getargs(prior),
        keywords=getkwargs(prior))
    _sb_gp_prior_stmt(lhs,
        (; _sb_gp_scale_prior(spec, plan.spelling; positive)..., plan.mod))
end

function _sb_hyper_param_stmts!(body, hyper, plan)
    nm = _sb_hyper_names(hyper)
    vec = hyper === :length_scale ? :rho_vec : :sigma_vec
    if isnothing(plan)
        # Mixed model: this hyper keeps today's shared sampled scalar,
        # broadcast to one value per group for the uniform deffun call.
        if hyper === :length_scale
            push!(body, :($(nm.sampled) ~ lognormal(0., 1.; lower=rho_lower)))
        else
            push!(body, :($(nm.sampled) ~ lognormal(0., 1.; lower=0.)))
        end
        push!(body, :($vec = rep_vector($(nm.sampled), G)))
        return nothing
    end
    plan.intercept && push!(body, :($(nm.beta) ~ normal(0., 1.)))
    parts = plan.intercept ? Any[nm.beta] : Any[]
    for column in plan.slopes
        beta = _sb_hyper_slope(hyper, column)
        prior = get(plan.slope_priors, column, nothing)
        push!(body, isnothing(prior) ? :($beta ~ normal(0., 1.)) :
            _sb_hyper_prior_stmt(beta, prior, plan; positive=false))
        push!(parts, :($beta * $(_sb_hyper_column(column))))
    end
    if !isempty(plan.ranefs)
        push!(body, isnothing(plan.sd_prior) ? :($(nm.sd) ~ normal(0., 1.; lower=0.)) :
            _sb_hyper_prior_stmt(nm.sd, plan.sd_prior, plan; positive=true))
        push!(body, :($(nm.z) ~ std_normal(; n=G)))
        push!(body, :($(nm.r) = $(nm.sd) * $(nm.z)))
        push!(parts, nm.r)
    end
    eta_rhs = isempty(plan.ranefs) && isempty(plan.slopes) ? :(rep_vector($(nm.beta), G)) :
        reduce((a, b) -> :($a + $b), parts)
    push!(body, :($(nm.eta) = $eta_rhs))
    # Vectorized link inversion; the rho floor applies per element inside
    # the deffun (a `@slic` body cannot loop over groups).
    push!(body, :($vec = exp($(nm.eta))))
    nothing
end

function _sb_hyper_intercept_stmt(hyper, plan, cfg, spelling)
    nm = _sb_hyper_names(hyper)
    if isnothing(plan)
        return _sb_gp_prior_stmt(nm.sampled, cfg)
    end
    plan.intercept || error(
        "sbimpl: hyper-predictor `$spelling` has no intercept, but " *
        "`$hyper(...)` sets an intercept prior; add `1` to the " *
        "hyper-predictor or drop the prior statement")
    _sb_gp_prior_stmt(nm.beta, cfg)
end


# The configured hyperparameters of a hyper-predicted GP term: the prior
# statements of its predicted hypers' intercepts and of its sampled ones, and
# the input assignments of the sampled ones held at a known value (a predicted
# hyper cannot be known; `_sb_term_entry_config` refuses that pair).
function _sb_hyper_configured(term_overrides, t, rho_plan, sigma_plan)
    stmts = Any[]
    for (hyper, slot, plan) in ((:length_scale, :length_scale, rho_plan),
                                (:sd, :sigma, sigma_plan))
        cfg = _sb_term_cfg(term_overrides, t, slot)
        isnothing(cfg) && continue
        push!(stmts, _sb_known_cfg(cfg) ?
            Expr(:(=), _sb_hyper_names(hyper).sampled, _sb_known_input(cfg.slot)) :
            _sb_derived_cfg(cfg) ? _sb_derived_assignment(_sb_hyper_names(hyper).sampled, cfg) :
            _sb_hyper_intercept_stmt(hyper, plan, cfg,
                isnothing(plan) ? "" : plan.spelling))
    end
    stmts
end

# The level weights of a hyper-predicted grouped HSGP with `cor=`, correlated as
# in the shared-scale submodels before the per-group spectral scales multiply
# them (src/level_correlation.jl, `_brm_check_hyper_level_correlation`). The
# multigroup coherences read the shared length scale as a per-axis `rho`, as
# in `_sb_hsgp_by`.
_sb_hsgp_hyper_levels(base, ::Nothing) = base
_sb_hsgp_hyper_levels(base, ::_BRMLevelCorrelation) =
    _sb_level_correlated_input(base, :beta)
_sb_hsgp_hyper_levels(base, ::_BRMMultigroupCorrelation) =
    _sb_multigroup_input(base, :beta)
function _sb_hsgp_hyper_levels(base, lc::_BRMMultigroupCoordinates)
    weights = isempty(lc.positions) ? _SB_MULTIGROUP_COORDINATE_WEIGHTS :
        _SB_MULTIGROUP_INDUCING_WEIGHTS
    model = _sb_multigroup_input(base, :beta, weights)
    isnothing(lc.lambda) ? _sb_multigroup_own_lambda(model) : model
end
_sb_hsgp_hyper_level_inputs!(_body, ::Union{Nothing,_BRMLevelCorrelation}) = nothing
_sb_hsgp_hyper_level_inputs!(body,
        ::Union{_BRMMultigroupCorrelation,_BRMMultigroupCoordinates}) =
    push!(body, :(rho = rep_vector(rho_iso, dims(omega2)[2])))

# Ungrouped scalar variant: one predicted value, so four spliced statements
# onto today's submodel — no generator, no duplication of the base.
function _sb_gp_hyper_submodel_expr(submodel::Symbol, term_overrides, t,
                                    rho_plan, sigma_plan)
    base = _sb_gp_submodel(Val(submodel))
    stmts = Any[]
    for (hyper, plan, det) in ((:length_scale, rho_plan,
                                :(rho_iso = fmax(exp(beta0_rho), rho_lower))),
                               (:sd, sigma_plan, :(sigma = exp(beta0_sigma))))
        isnothing(plan) && continue
        isempty(plan.ranefs) || error(
            "sbimpl: internal error — hyper ranef reached ungrouped lowering " *
            "(B1 should have refused it)")
        nm = _sb_hyper_names(hyper)
        plan.intercept || error(
            "sbimpl: internal error — ungrouped hyper-predictor without " *
            "intercept or ranef (B1 should have refused it)")
        push!(stmts, :($(nm.beta) ~ normal(0., 1.)))
        push!(stmts, det)
    end
    Base.merge(base, stmts...,
        _sb_hyper_configured(term_overrides, t, rho_plan, sigma_plan)...)
end

# The three penalty blocks of a tensor smooth, in the order `_sb_t2` samples
# them. Fixed here so the public component name and the vector index cannot
# drift apart.
const _SB_T2_BLOCKS = (:rr, :rn, :nr)

# Shared preparation resolves addresses, term geometry, slots, ambiguity, and
# precedence.  sbimpl only converts each winning prior to its Stan emission
# configuration.  Val dispatch keeps newly introduced slots fail-closed.
_sb_term_prior_spelling(entry) = _brm_term_prior_spelling(entry.spec)
_sb_term_slot_config(::Val{:sd}, entry) = (; prior=entry.spec.expression)
_sb_term_slot_config(::Val{:sd_rr}, entry) = (; prior=entry.spec.expression)
_sb_term_slot_config(::Val{:sd_rn}, entry) = (; prior=entry.spec.expression)
_sb_term_slot_config(::Val{:sd_nr}, entry) = (; prior=entry.spec.expression)
_sb_term_slot_config(::Val{:sigma}, entry) =
    _sb_gp_scale_prior(entry.spec, _sb_term_prior_spelling(entry);
        default=getf(entry.term) in (dar, rw, cdar) ?
            "`Normal(0, 0.2)` truncated to be positive" :
        getf(entry.term) === car ? "`Normal(0, 1)` truncated to be positive" :
            "`LogNormal(0, 1)` truncated to be positive")
_sb_term_slot_config(::Val{:ar}, entry) =
    _sb_dar_ar_prior(entry.spec, _sb_term_prior_spelling(entry))
_sb_term_slot_config(::Val{:mixing}, entry) = merge(
    _sb_dar_ar_prior(entry.spec, _sb_term_prior_spelling(entry);
                     what="BYM2 mixing share"),
    (; spelling=_sb_term_prior_spelling(entry)))
# The address spelling travels with the length-scale configuration so the
# emitter can name it when the fitted floor rules out a floor-marked prior.
_sb_term_slot_config(::Val{:length_scale}, entry) = merge(
    _sb_gp_scale_prior(entry.spec, _sb_term_prior_spelling(entry)),
    (; spelling=_sb_term_prior_spelling(entry)))
_sb_term_slot_config(::Val{:simplex}, entry) =
    (; spec=entry.spec, prior=entry.spec.expression)
# A term prior replaces a statement of a BRM-owned submodel, which is traced in
# BRM's module. The configuration therefore carries the model's module, where a
# caller's custom family is defined (`_sb_caller_prior_call`). It reaches every
# route a term takes, as the direct `mo1`, the population `mo` and the `mo` of a
# random-effects block do.
_sb_term_slot_config(slot::Val, entry, mod::Module) =
    (; _sb_term_slot_config(slot, entry)..., mod)
_sb_term_slot_config(::Val{:latent}, entry) = (; prior=entry.spec.expression)

function _sb_term_prior_overrides(brmi::BRMI;
        resolved=_brm_resolve_term_priors(brmi; prefix="sbimpl"),
        hyper_plans=_sb_collect_hyper_plans(brmi),
        mod::Module=@__MODULE__)
    # An authored hyper-predictor retargets its override to a log intercept.
    # Determine that target before preparing support: positive shared-scale
    # bounds must not leak onto the intercept, and negative Uniform endpoints
    # are valid there. Explicit prior support still travels with the expression.
    intercepts = Set((plan.lp, plan.term_key,
        plan.hyper === :sd ? :sigma : plan.hyper) for plan in hyper_plans)
    Dict{Symbol,Dict{Symbol,Any}}(
        lp => Dict{Symbol,Any}(
            key => Dict{Symbol,Any}(
                slot => _sb_term_entry_config(Val(slot), entry, (lp, key, slot) in intercepts, mod)
                for (slot, entry) in slots)
            for (key, slots) in terms)
        for (lp, terms) in resolved)
end

function _sb_term_entry_config(slot::Val, entry, hyper_intercept::Bool, mod::Module)
    spelling = _sb_term_prior_spelling(entry)
    if _brm_is_assigned_term_value(entry.spec.expression)
        hyper_intercept && error(
            "sbimpl: `$spelling = $(entry.spec.expression)` sets the parameter " *
            "to a value, but a `log(...) ~ <formula>` hyper-predictor " *
            "predicts it; keep one of the two statements")
        _brm_is_derived_term_value(entry.spec.expression) && return (;
            derived=entry.spec.expression.expression, spelling, slot=_sb_slot_name(slot))
        return (; known=entry.spec.expression.value, spelling, slot=_sb_slot_name(slot))
    end
    hyper_intercept ? (; _sb_hyper_intercept_scale_prior(entry)..., mod) :
        _sb_term_slot_config(slot, entry, mod)
end

_sb_slot_name(::Val{slot}) where {slot} = slot

# Whether a resolved term-slot configuration holds a known value rather than a
# prior.
_sb_known_cfg(cfg) = hasproperty(cfg, :known)
# Whether it sets the parameter to an expression over model values.
_sb_derived_cfg(cfg) = hasproperty(cfg, :derived)

# `name = <expression>` for a parameter set to model values
# (`sd(lp, hsgp(x)) = sqrt(log1pexp(s))`). The submodel reads every model
# value through its own prior input (`_sb_term_model_call`), as a prior's
# hyperparameters do. An anisotropic term's `rho :: vector[n_axes]` takes the
# one expression at every axis.
function _sb_derived_assignment(lhs, cfg)
    value = _sb_bind_prior_references(_sb_effect_prior_arg(cfg.derived),
        _sb_prior_references(cfg.derived))
    Meta.isexpr(lhs, :(::), 2) && Meta.isexpr(lhs.args[2], :ref) &&
        lhs.args[2].args[1] === :vector || return Expr(:(=), _sb_decl_name(lhs), value)
    Expr(:(=), lhs, Expr(:call, :rep_vector, value, lhs.args[2].args[2]))
end

# A term whose emission has no seam for a derived parameter refuses it by name.
_sb_refuse_derived(cfg, what) = !isnothing(cfg) && _sb_derived_cfg(cfg) && error(
    "sbimpl: `$(cfg.spelling) = $(cfg.derived)` sets $what to an expression over " *
    "model values, which SBBRMI does not lower for this term yet; give it a " *
    "prior (`~`) or a known value")

# A known value reaches its term submodel as an input, `brm_known_<slot>`,
# bound to the term's own static datum `<term>_known_<slot>`
# (`_sb_term_model_call`): data a submodel binds itself would be one global
# name that every term instance shares.
_sb_known_input(slot::Symbol) = Symbol(:brm_known_, slot)
_sb_is_known_input(x) = x isa Symbol && startswith(String(x), "brm_known_")

# Registers each known value of `term` as the static datum
# `<stem>_known_<name>` (a fitted constant `reprocess` keeps) and returns its
# input binding.
function _sb_known_term_inputs!(data, stem, values)
    isempty(values) && return Pair{Symbol,Symbol}[]
    isnothing(data) && error(
        "sbimpl: internal error — a known term value reached a term call " *
        "without its data")
    map(collect(values)) do (name, value)
        key = Symbol(stem, :_known_, name)
        data[key] = value
        _sb_record_static!(data, key)
        _sb_known_input(name) => key
    end
end

# The parameter name a submodel statement's LHS declares (`rho` in
# `rho :: vector[n_axes]`).
_sb_decl_name(lhs::Symbol) = lhs
_sb_decl_name(lhs::Expr) = Meta.isexpr(lhs, :(::), 2) ? _sb_decl_name(lhs.args[1]) :
    error("sbimpl: internal error — no declared name in `$lhs`")

# A term submodel with its configured parameters, one `(lhs, cfg)` pair per
# slot (`nothing` when unconfigured): a prior replaces the parameter's
# statement, keeping its declaration, and a known value replaces it with an
# assignment from its input (`_sb_known_assignment`).
function _sb_configured_term_submodel(base, slots...)
    stmts = Any[]
    for (lhs, cfg) in slots
        isnothing(cfg) && continue
        push!(stmts, _sb_known_cfg(cfg) ? _sb_known_assignment(lhs, cfg.slot) :
            _sb_derived_cfg(cfg) ? _sb_derived_assignment(lhs, cfg) :
            _sb_gp_prior_stmt(lhs, cfg))
    end
    Base.merge(base, stmts...)
end

# `name = brm_known_<slot>`. A vector declaration (an anisotropic term's
# `rho :: vector[n_axes]`) is sized by the input itself: its length was
# checked against the axes when the known value was resolved, and StanBlocks
# compares declared and inferred sizes by name.
function _sb_known_assignment(lhs, slot::Symbol)
    input = _sb_known_input(slot)
    Meta.isexpr(lhs, :(::), 2) && Meta.isexpr(lhs.args[2], :ref) &&
        lhs.args[2].args[1] === :vector || return Expr(:(=), _sb_decl_name(lhs), input)
    Expr(:(=), Expr(:(::), _sb_decl_name(lhs),
        Expr(:ref, :vector, :(dims($input)[1]))), input)
end

function _sb_hyper_intercept_scale_prior(entry)
    _brm_has_floor_marker(entry.spec.expression) && error(
        "sbimpl: `$(_sb_term_prior_spelling(entry))` uses `length_scale_floor`, " *
        "but a hyper-predicted length scale's prior is its log-scale intercept; " *
        "the floor already binds per group")
    _sb_gp_scale_prior(entry.spec, _sb_term_prior_spelling(entry); positive=false)
end

# ---- readers for the resolved term dict -------------------------------------
#
# One function per configurable parameter. Each returns the EMISSION expression
# for both cases, so the default an unconfigured formula gets is written down
# exactly once instead of once per call site.

_sb_term_cfg(term_overrides, t, slot) = begin
    per_term = _brm_term_override(term_overrides, t)
    isnothing(per_term) ? nothing : get(per_term, slot, nothing)
end

_sb_term_prior_input(name::Symbol) = Symbol(:brm_prior_input_, name)
_sb_prior_references(value) = sort!(collect(
    _brm_operation_references!(Set{Symbol}(), value)))
_sb_bind_prior_references(value, refs) = value
_sb_bind_prior_references(value::Symbol, refs) =
    value in refs ? _sb_term_prior_input(value) : value
function _sb_bind_prior_references(value::Expr, refs)
    if value.head in (:call, :kw)
        return Expr(value.head, first(value.args),
            (_sb_bind_prior_references(arg, refs) for arg in value.args[2:end])...)
    end
    Expr(value.head, (_sb_bind_prior_references(arg, refs) for arg in value.args)...)
end

# A spliced term is its own SLIC scope. Supply the prior's model inputs through
# explicit kwargs and distinct local names, including when an outer parameter
# happens to have the same name as a term-owned parameter (for example rho).
#
# A known value (`length_scale(lp, hsgp(x)) = value`) becomes the static datum
# `<stem>_known_<slot>` in `data`, read through `_sb_known_input`.
function _sb_term_model_call(submodel, overrides, term; data=nothing, stem=nothing,
                             hyper_priors=(),
                             kwargs...)
    per_term = _brm_term_override(overrides, term)
    refs = _sb_prior_references(per_term)
    for p in hyper_priors
        for prior in (values(p.slope_priors)..., p.sd_prior)
            isnothing(prior) || union!(refs, _sb_prior_references(prior))
        end
    end
    args = Any[Expr(:kw, key, value) for (key, value) in pairs(kwargs)]
    append!(args, (Expr(:kw, _sb_term_prior_input(ref), ref) for ref in refs))
    known = isnothing(per_term) ? () :
        [cfg.slot => cfg.known for cfg in values(per_term) if _sb_known_cfg(cfg)]
    append!(args, (Expr(:kw, input, key)
                   for (input, key) in _sb_known_term_inputs!(data, stem, known)))
    Expr(:call, submodel, Expr(:parameters, args...))
end

# the smoothing term's semantic SD prior expression: the default is the
# half-standard-normal an unmentioned scale keeps, family 1 the exponential.
# `slots` fixes both the length and the block order, so the addressed component
# and the sampled vector index cannot drift apart.
_sb_term_sd_slots(::typeof(s)) = (:sd,)
_sb_term_sd_slots(::typeof(t2)) = map(c -> Symbol(:sd_, c), _SB_T2_BLOCKS)

# A smooth whose smoothing scales are held at known values
# (`sd(lp, s(x)) = value`, `sd(lp, t2(x, z), rr) = value`): every scale known
# reads `sd_pen` from its static datum; otherwise the remaining scales are
# sampled with their priors as `sd_pen_free` and scattered beside the known
# ones, as a random-effect block mixes known and sampled margins. The known
# values and their positions are the term's static data
# (`_sb_known_term_inputs!`).
function _sb_known_term_sd_submodel(base, cfgs, known; mod::Module, data, stem)
    values = Float64[cfgs[i].known for i in known]
    if length(known) == length(cfgs)
        inputs = _sb_known_term_inputs!(data, stem, (:sd_pen => values,))
        model = Base.merge(base, Expr(:(=), :sd_pen, _sb_known_input(:sd_pen)))
        return (; model, kwargs=(; inputs...))
    end
    free = setdiff(eachindex(cfgs), known)
    priors = Any[isnothing(cfgs[i]) ? ExprColumn(Normal) : cfgs[i].prior for i in free]
    prior = _sb_vector_prior_statement(:sd_pen_free, :sd_pen_free, priors,
        length(free); positive=true, mod, scope=base.mod)
    rhs = _sb_bind_vector_prior_inputs(prior.statement.args[3], prior.dependencies)
    inputs = _sb_known_term_inputs!(data, stem, (:sd_pen => values,
        :sd_pen_free_idx => free, :sd_pen_idx => known))
    scatter = :(sd_pen = brm_scatter_margins(sd_pen_free,
        $(_sb_known_input(:sd_pen)), $(_sb_known_input(:sd_pen_free_idx)),
        $(_sb_known_input(:sd_pen_idx)), $(length(cfgs))))
    model = Base.merge(base, Expr(:call, :~, prior.statement.args[2], rhs), scatter)
    (; model, kwargs=(; inputs...,
        (_sb_term_prior_input(d) => d for d in prior.dependencies)...))
end

# A monotonic term always keeps the historical `alpha` input because it sizes
# the typed simplex declaration.  Shared preparation normalizes Dirichlet's
# scalar/variadic shorthand to one vector-valued call; arbitrary simplex
# distributions replace the density statement while inheriting that type.
_sb_mo_concentration_expr(value::AbstractVector) =
    Expr(:vect, map(_sb_effect_prior_arg, value)...)
function _sb_mo_concentration_expr(value::ExprColumn)
    getf(value) === fill || return _sb_effect_prior_arg(value)
    concentration, n = getargs(value, 2)
    Expr(:call, :rep_vector, _sb_effect_prior_arg(concentration), n)
end
_sb_mo_concentration_expr(value) = _sb_effect_prior_arg(value)

# The concentration is data named after the term (`<term>_alpha`), never text of
# the program, so one Stan program serves every level count (user principle
# `0ikeidi`). Its `:mo_alpha` record replays it over the levels the column
# replays with (`reprocess`).
function _sb_mo_alpha!(data, name, alpha::AbstractVector{<:Real}, raw_ref, levels)
    key = Symbol(name, :_alpha)
    data[key] = collect(Float64, alpha)
    _sb_record_preproc!(data, key, PreprocEntry(:mo_alpha,
        (; levels=collect(levels), alpha=data[key]), raw_ref, true))
    key
end
_sb_mo_alpha!(_data, _name, alpha, _raw_ref, _levels) = alpha

# Location/scale of a latent-covariate term. The (0, 1) default preserves the
# historical `me` contract and is also the interval-predictor default.
function _sb_me_latent_args(term_overrides, t)
    cfg = _sb_term_cfg(term_overrides, t, :latent)
    isnothing(cfg) ? (0.0, 1.0) : _sb_effect_normal_args(cfg.prior)
end


function _sb_interval_censored_predictor_plan(x_name::Symbol, x_raw,
                                               upper_name::Symbol, upper_raw,
                                               lower::Real=0.0)
    x = collect(Float64, _sb_real_vec(:interval_censored, x_name, x_raw))
    upper = collect(Float64,
        _sb_real_vec(:interval_censored, upper_name, upper_raw))
    isempty(x) && error(
        "sbimpl: interval-censored predictor `$x_name` cannot be empty")
    length(x) == length(upper) || error(
        "sbimpl: interval-censored predictor `$x_name` and LLOQ column " *
        "`$upper_name` must have equal lengths ($(length(x)) vs " *
        "$(length(upper)))")
    all(isfinite, x) || error(
        "sbimpl: interval-censored predictor `$x_name` must be finite")
    all(isfinite, upper) || error(
        "sbimpl: interval-censored predictor LLOQs `$upper_name` " *
        "must be finite")
    isfinite(lower) || error(
        "sbimpl: interval-censored predictor lower bound must be finite")
    invalid = findfirst(i -> x[i] < upper[i], eachindex(x))
    isnothing(invalid) || error(
        "sbimpl: interval-censored predictor row $invalid has `$x_name` = " *
        "$(x[invalid]) below its LLOQ $(upper[invalid]); under the `x == LLOQ` " *
        "BLOQ convention, quantified values must exceed LLOQ")
    Jinterval = findall(i -> x[i] == upper[i], eachindex(x))
    isempty(Jinterval) && error(
        "sbimpl: `interval_censored($x_name; upper=$upper_name)` has no BLOQ " *
        "rows (`$x_name == $upper_name`); use `$x_name` directly")
    invalid_bound = findfirst(i -> lower >= upper[i], Jinterval)
    isnothing(invalid_bound) || error(
        "sbimpl: interval-censored predictor row $(Jinterval[invalid_bound]) " *
        "requires lower < LLOQ, got $lower >= " *
        "$(upper[Jinterval[invalid_bound]])")
    Jexact = findall(i -> x[i] > upper[i], eachindex(x))
    (; x_exact=x[Jexact], x_lower=fill(Float64(lower), length(Jinterval)),
       x_upper=upper[Jinterval], Jexact=collect(Int, Jexact),
       Jinterval=collect(Int, Jinterval))
end

# ---- gp / hsgp length scale and marginal amplitude --------------------------
#
# `rho` and `sigma` are strictly positive scales. The returned record keeps
# their structural declaration bounds beside the retained prior call
# because an override must reproduce the whole base statement: `Base.merge`
# replaces a matching-named statement wholesale, so a dropped `lower=` leaves
# the parameter unconstrained and a `Uniform` density whose declaration does
# not match its support is -Inf everywhere the sampler starts.
function _sb_gp_scale_prior(spec, spelling::AbstractString; positive::Bool=true,
                            default="`LogNormal(0, 1)` truncated to be positive")
    T = _as_distribution_type(spec.family)
    if isnothing(T) || !(T <: Uniform)
        args = map(x -> x isa Real ? Float64(x) : x, spec.arguments)
        prior = ExprColumn(spec.family, args...; spec.keywords...)
        return (; prior, lower=positive ? 0.0 : nothing, upper=nothing)
    end
    args = map(_sb_effect_prior_arg, spec.arguments)
    stan_args = _sb_stan_dist_args(T, Tuple(args))
    length(stan_args) == 2 || error(
        "sbimpl: `$spelling ~ Uniform(...)` requires lower and upper bounds")
    lower, upper = stan_args
    # A floor-marked lower end is the nonnegative validity floor itself, so the
    # Uniform's own support is the whole declaration (decision 1fk9b29).
    lower === :rho_lower && return (prior=spec.expression, lower=nothing, upper=nothing)
    (lower isa Real && upper isa Real) || return (
        prior=spec.expression, lower=positive ? 0.0 : nothing, upper=nothing)
    upper > lower && (!positive || lower >= 0) || error(
        "sbimpl: `$spelling ~ Uniform($lower, $upper)` needs " *
        (positive ? "`0 <= lower < upper` for a positive scale." : "`lower < upper`."))
    (; prior=spec.expression, lower=Float64(lower), upper=Float64(upper))
end

_sb_gp_scale_const(x::Real) = Float64(x)
function _sb_gp_scale_const(x)
    (Meta.isexpr(x, :call) && length(x.args) == 3 && x.args[1] === Symbol("./") &&
     x.args[2] isa Real && x.args[3] isa Real) || error(
        "sbimpl: bounded persistence prior takes numeric formula constants, got $(repr(x))")
    Float64(x.args[2] / x.args[3])
end

# A differenced-AR persistence (or a BYM2 mixing share) is a unit-interval
# coefficient. Its declaration carries that structural support independently of
# the configured prior kernel.
# Uniform additionally narrows the declaration to its explicit support.
function _sb_dar_ar_prior(spec, spelling::AbstractString;
                          what="differenced-AR persistence")
    T = _as_distribution_type(spec.family)
    if !isnothing(T) && T <: Uniform
        args = map(_sb_effect_prior_arg, spec.arguments)
        stan_args = _sb_stan_dist_args(T, Tuple(args))
        lower, upper = stan_args
        (lower isa Real && upper isa Real) || return (
            prior=spec.expression, lower=0.0, upper=1.0)
        (0 <= lower < upper <= 1) || error(
            "sbimpl: `$spelling ~ Uniform($lower, $upper)` must stay inside " *
            "the $what bounds `[0, 1]`.")
        return (; prior=spec.expression, lower, upper)
    end
    (; prior=spec.expression, lower=0.0, upper=1.0)
end


_sb_gp_rho_lhs(::Val{:_sb_gp}) = :rho
_sb_gp_rho_lhs(::Val{:_sb_gp_aniso}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_aniso}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_partial}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_partial_aniso}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_levelcor}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_levelcor}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_multigroup}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_multigroup}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_multigroup_coordinates}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_multigroup_coordinates}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_multigroup_inducing}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_multigroup_inducing}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_multigroup_coordinates_lambda}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_multigroup_coordinates_lambda}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_multigroup_inducing_lambda}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_multigroup_inducing_lambda}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_orthogonal}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_centered}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_gp_periodic}) = :rho
_sb_gp_rho_lhs(::Val{:_sb_hsgp_periodic}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_aniso_matern}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_matern}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_levelcor_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_levelcor_matern}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_orthogonal_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_centered_matern}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_kernel}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_aniso_kernel}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_kernel}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_kernel}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_levelcor_kernel}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_by_aniso_levelcor_kernel}) = :(rho :: vector[n_axes])
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_kernel}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_orthogonal_kernel}) = :rho_iso
_sb_gp_rho_lhs(::Val{:_sb_hsgp_latent_centered_kernel}) = :rho_iso

function _sb_gp_prior_stmt(lhs, cfg)
    stmts = Any[]
    _sb_emit_prior!(stmts, lhs, getf(cfg.prior), cfg.prior) || error(
        "sbimpl: term prior `$(getf(cfg.prior))` has no Stan translation; " *
        "add a backend-local mapping or specialized `_sb_emit_prior!` method")
    stmt = _sb_apply_prior_bounds!(only(stmts), cfg.prior; lower=cfg.lower, upper=cfg.upper)
    stmt.args[3] = _sb_bind_prior_references(
        _sb_caller_prior_call(stmt.args[3], cfg.mod, "term-prior"),
        _sb_prior_references(cfg.prior))
    _sb_restricted_prior!(stmt)
end

# Symbol in, Symbol out when nothing is configured: an unconfigured formula keeps
# emitting the bare submodel name its transpile module resolves, and only a
# configured one pays for a merged `SlicModel` VALUE spliced into the generated
# call site.
function _sb_gp_submodel_expr(submodel::Symbol, term_overrides, t)
    rho_cfg = _sb_term_cfg(term_overrides, t, :length_scale)
    sigma_cfg = _sb_term_cfg(term_overrides, t, :sigma)
    (isnothing(rho_cfg) && isnothing(sigma_cfg)) && return submodel
    v = Val(submodel)
    _sb_configured_term_submodel(_sb_gp_submodel(v),
        (_sb_gp_rho_lhs(v), rho_cfg), (:sigma, sigma_cfg))
end


# The single carrier every prior surface rides on. Folding the term dict into
# the record `_sb_effect_prior_overrides` already produces keeps the whole
# threading path — nine `_sb_emit!`/`_sb_sampling!` signatures deep — unchanged,
# and lets a formula that configures ONLY a term parameter still reach
# `_sb_linear_predictor!`. `mod` is the module the model is traced in.
Base.@nospecializeinfer function _sb_prior_overrides(@nospecialize(brmi::BRMI);
        term_priors=_brm_resolve_term_priors(brmi; prefix="sbimpl"),
        hyper_plans=_sb_collect_hyper_plans(brmi),
        frozen_preproc=nothing, mod::Module=@__MODULE__)
    effects = _sb_effect_prior_overrides(brmi; frozen_preproc, prepared=true)
    terms = _sb_term_prior_overrides(brmi; resolved=term_priors, hyper_plans, mod)
    isempty(terms) && return effects
    out = Dict{Symbol,Any}()
    for lp in union(keys(effects), keys(terms))
        e = get(effects, lp, nothing)
        out[lp] = (; pop = isnothing(e) ? nothing : e.pop,
                     cat = isnothing(e) ? Dict{Symbol,Any}() : e.cat,
                     term = get(terms, lp, Dict{Symbol,Any}()))
    end
    out
end

function _sb_cat_address_map(brmi::BRMI, lhs::Symbol)
    _sb_cat_address_map(_sb_cat_entries(brmi, lhs))
end

function _sb_cat_address_map(entries)
    out = Dict{Symbol,Symbol}()
    isnothing(entries) && return out
    # Exact emitted names bind first and are never displaced: a `mu ~ factor(g) +
    # factor(g; ref=3)` emits `g` AND `g__ref_3`, and the latter's stripped alias
    # `g` must not steal the former's own name. Aliases then fill in only where
    # they are unambiguous -- an alias wanted by two blocks binds to neither, so
    # such a model refuses the address instead of silently priming one block.
    exact = Set{Symbol}(e.address for e in entries)
    for e in entries
        out[e.address] = e.emitted
    end
    clashes = Set{Symbol}()
    for e in entries, a in _sb_cat_addresses(e.address)
        a in exact && continue
        haskey(out, a) && out[a] !== e.emitted && (push!(clashes, a); continue)
        out[a] = e.emitted
    end
    foreach(a -> delete!(out, a), clashes)
    out
end

# Term addresses fan out over the positions of their emitted columns.
function _sb_design_block_positions(columns)
    out = Dict{Symbol,Vector{Int}}()
    for (i, c) in enumerate(columns), address in c.effect_addresses
        address === c.label || push!(get!(Vector{Int}, out, address), i)
    end
    out
end

_popcoef_show(t::ExprColumn) = string(getf(t))
_popcoef_show(t::NamedColumn) = string(name(t))
_popcoef_show(t) = string(t)

# Classify a predictor term as "direct" (allocates its own parameters, no
# popefs multiplication). Integer-backed NamedColumns are
# treated as treatment-coded categoricals; floats go through popefs.
# Value-narrowing chain: returns the underlying integer/categorical level
# vector if `t` is a NamedColumn over a DataColumn over a categorical-shaped
# vector, else `nothing`. Replaces the old Bool-predicate trio
# (`_sb_is_categorical` / `_is_cat_data` / `_is_cat_vec`); call sites compose
# with `isnothing(_sb_cat_levels(t))` instead of carrying the predicate.
_sb_cat_levels(t::NamedColumn) = _sb_cat_levels_data(parent(t))
_sb_cat_levels(_t) = nothing

_sb_cat_levels_data(d::DataColumn) = _sb_cat_levels_vec(parent(d))
_sb_cat_levels_data(_d) = nothing

_sb_cat_levels_vec(v::AbstractVector{<:Integer}) = v
_sb_cat_levels_vec(v::CA.CategoricalVector) = v
_sb_cat_levels_vec(v::_SBReleveledFactor{<:AbstractString}) = v
_sb_cat_levels_vec(v::_SBFittedLevels{<:Union{Missing,CA.CategoricalValue}}) = v
_sb_cat_levels_vec(_v) = nothing

# Random slopes follow the shared formula classifier, including plain strings.
# Keep this separate from `_sb_cat_levels`: population string terms use the
# shared design matrix, not the dedicated integer/categorical `cat_*` blocks.
_sb_ranef_levels(t::NamedColumn) =
    isnothing(_brm_categorical_term_block(t)) ? nothing : parent(parent(t))
_sb_ranef_levels(_t) = nothing

# A bare integer-typed column in a population formula is treatment-coded
# into its own `cat_<lp>_<col>` block and is ABSENT from `beta_pop` -- the
# Integer-means-categorical rule -- which reads as "dropped" to a consumer
# summarizing `beta_pop` (snag brm-int-predicto-b36205e3: a bambi
# replication with `sex::Vector{Int}` cost a full refit cycle to exactly
# that misdiagnosis). Name the reinterpretation once per predictor, with
# the emitted block and both spellings that silence it. Walks the RAW
# additive terms so explicit `factor(...)` (which `_sb_terms` rewrites to an
# otherwise identical NamedColumn) and `CategoricalVector` columns stay
# silent; the classifier routes every bare integer NamedColumn to the cat
# path, so the predicate below matches emission exactly. The `_id` is keyed
# by predictor: a second model reusing the same predictor name stays silent
# for the session, and so does every frozen-preproc replay rebuild.
function _sb_warn_implicit_integer_categoricals!(target::Symbol, brmi_key::Symbol, rhs)
    cols = Tuple{Symbol,Type}[]
    for t in _brm_additive_terms(rhs)
        t isa NamedColumn || continue
        lvls = _sb_cat_levels(t)
        lvls isa AbstractVector{<:Integer} || continue
        any(c -> c[1] === name(t), cols) || push!(cols, (name(t), typeof(lvls)))
    end
    isempty(cols) && return nothing
    if length(cols) == 1
        (nm, T) = only(cols)
        block = _sb_cat_block_name(target, nm)
        msg = "sbimpl: predictor `$brmi_key` — bare column `$nm` (`$T`) " *
            "has integer element type, so it is emitted as categorical block " *
            "`$block` (absent from `beta_pop`), not as a numeric slope. Wrap " *
            "it in `protect($nm)` for a numeric coefficient, or write " *
            "`factor($nm)` / pass a `CategoricalVector` to declare the " *
            "categorical intent — either silences this warning."
    else
        col_list = join(["`$(nm)` (`$T`)" for (nm, T) in cols], ", ")
        block_list = join(["`$(_sb_cat_block_name(target, nm))`" for (nm, _) in cols], ", ")
        first_nm = first(cols)[1]
        msg = "sbimpl: predictor `$brmi_key` — bare columns $col_list " *
            "have integer element type, so they are emitted as categorical " *
            "blocks $block_list (absent from `beta_pop`), not as numeric " *
            "slopes. Wrap one in `protect($first_nm)` for a numeric " *
            "coefficient, or write `factor(...)` / pass `CategoricalVector`s " *
            "to declare the categorical intent — either silences this warning."
    end
    @warn msg maxlog=1 _id=Symbol(:sbimpl_implicit_categorical_, target)
    nothing
end

# Free-summand terms (no popefs beta): `mo1(c)`, `s(x)`, `t2(x,z)`, categoricals.
# Categoricals emit
# `cat_<lp>_<c> ~ _sb_cat(; x=<c>_idx, n_levels=<c>_n_levels)`.
# `mo1(c)` reuses `_sb_mo`; smooths own their complete fixed + penalized bases.
_sb_emit_direct!(stmts, data, target::Symbol, t::NamedColumn, summands;
                 cat_overrides=Dict{Symbol,Any}(), cat_r2d2=Dict{Symbol,NamedTuple}(),
                 cellmeans::Bool=false, mod::Module=@__MODULE__, kwargs...) = begin
    block = _sb_cat_block_name(target, name(t))
    _sb_emit_cat!(stmts, data, target, t, summands;
                  prior=get(cat_overrides, block, nothing),
                  r2d2=get(cat_r2d2, block, nothing), cellmeans, mod)
end
function _sb_emit_direct!(stmts, data, target::Symbol, t::ExprColumn, summands;
                          group_block_lookup=Dict(), cat_overrides=Dict{Symbol,Any}(),
                          cat_r2d2=Dict{Symbol,NamedTuple}(),
                          term_overrides=Dict{Symbol,Any}(),
                          cellmeans::Bool=false,
                          mod::Module=@__MODULE__)
    f = getf(t)
    if f === gp
        push!(summands, _sb_predictor_term!(stmts, data, f, t;
                                            target, group_block_lookup, term_overrides))
        return
    elseif f === hsgp
        push!(summands, _sb_predictor_term!(stmts, data, f, t;
                                            target, group_block_lookup,
                                            term_overrides))
        return
    elseif !isnothing(_sb_find_group_block(f, t, group_block_lookup))
        # Downstream group-block term in nested position: the prepass
        # allocated its block; its own `_sb_predictor_term!` method threads
        # the block into a per-observation contribution column.
        push!(summands, _sb_predictor_term!(stmts, data, f, t;
                                            target, group_block_lookup,
                                            term_overrides))
        return
    end
    _sb_emit_direct_expr!(stmts, data, target, getf(t), t, summands; term_overrides, mod)
end
function _sb_emit_direct_expr!(_stmts, data, _target::Symbol,
                               ::typeof(offset), t, summands; kwargs...)
    args = getargs(t)
    length(args) == 1 || error(
        "sbimpl: `offset(x)` expects exactly one positional argument, got $(length(args))")
    isempty(getkwargs(t)) || error("sbimpl: `offset(x)` does not accept keyword arguments")
    # Unlike `protect`, offset is a direct model expression: it may reference
    # raw data, an already-declared sampled scalar, or a composition of either.
    # `_sb_scalar_expr` preserves that provenance in the emitted Stan expression
    # and, critically, introduces no `popefs` coefficient.
    push!(summands, _sb_scalar_expr(only(args), data))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(mo1), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    inner_name, raw = _sb_inner_data(:mo1, only(getargs(t)))
    idx_name = Symbol(inner_name, :_idx)
    prepared = _sb_monotonic_state(data, t, target, inner_name, raw, idx_name)
    levels, idx = prepared.state.levels, prepared.state.idx
    n_levels = length(levels)
    # Carrier disambiguation follows `mo` (see `_sb_predictor_term!`): the
    # first `mo1(c)` keeps `mo1_<c>`; repeats take `mo1_<target>_<c>`.
    col_name = last(_sb_unique_structured_term_names(
        stmts, :mo1, string(inner_name), target; data, term=t))
    if n_levels < 2
        # Single-level factor: 0 increments -> the monotonic effect is
        # identically 0. Contribute a scalar `0.0` summand and NEVER ask Sb for
        # the `simplex[0]` that `_sb_mo`'s dirichlet would declare -- Stan rejects
        # a zero-dim SUM-constrained type (simplex / sum_to_zero_vector /
        # unit_vector). A scalar keeps the summand list non-empty (so the
        # assembler never emits `+()`) and broadcasts away against the other
        # vector summands, WITHOUT leaking a derived `mo1_<c>` data column that
        # `reprocess` could not regenerate. `mu ~ 1 + mo1(c)` stays a vector via
        # the intercept; a bare `mu ~ 0 + mo1(c)` degenerates to the scalar 0.
        push!(summands, 0.0)
        return
    end
    data[idx_name] = idx
    _sb_record_preproc!(data, idx_name, PreprocEntry(:mo, levels, inner_name, true))
    prior = _sb_mo_prior_plan(term_overrides, t, levels, data,
        col_name, inner_name)
    push!(stmts, Expr(:call, :~, col_name,
        _sb_term_model_call(prior.model, term_overrides, t;
                            x=idx_name, alpha=prior.alpha)))
    push!(summands, col_name)
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(s), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, s, t; target, term_overrides, mod))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(t2), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, t2, t; target, term_overrides, mod))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(dar), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, dar, t; target, term_overrides))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(rw), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, rw, t; target, term_overrides))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(cdar), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, cdar, t; target, term_overrides))
end
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(car), t, summands;
                               term_overrides=Dict{Symbol,Any}(),
                               mod::Module=@__MODULE__)
    push!(summands, _sb_predictor_term!(stmts, data, car, t; target, term_overrides))
end
_sb_emit_direct_expr!(_stmts, _data, _target::Symbol, f, _t, _summands; kwargs...) =
    error("sbimpl: unsupported direct-summand term `$f`")


function _sb_cat_levels_for_emission(data, idx_name::Symbol, raw_ref, raw)
    frozen = _sb_frozen_preproc_entry(data, idx_name, :factor, raw_ref)
    isnothing(frozen) ? _brm_fit_levels(raw) : frozen.const_
end


# Expand a ranef LHS term into one-or-more design-matrix column references.
# Continuous/intercept terms produce a single column; categorical NamedColumns
# expand to K-1 treatment-coded dummy columns (level 1 is reference), matching
# the design-matrix that brms / lme4 build for `(1 + c | g)`. The first
# categorical term of an intercept-free LHS arrives wrapped as `_SBCellMeansTerm`
# and expands to all K per-level columns instead -- their `(0 + c | g)`.
# `gterms` is the full LHS-terms list of the current ranef block, threaded so
# an intercept term (`t === 1`) can probe peer terms in the same block for a
# deterministic length probe (analogous to how `pop_terms` is threaded on the
# population path; see `_sb_pop_cols!`).
# `group_idx` names this block's per-row grouping index. A Z column's row axis
# IS the grouping factor's by construction, so passing it settles the intercept
# length probe outright (tier 1c) instead of leaving it to guess — see
# `_sb_predictor_col(::Int, ...)`. Callers that have no flat per-row index in
# hand omit it; `mm(...)`'s `<mm>_idx` is an n_obs x n_memberships MATRIX, so
# `num_elements` would give it rows*cols and it is deliberately NOT threaded.
function _sb_ranef_cols!(cols, data, stmts, t, gterms=(); group_idx=nothing,
                         term_overrides=Dict{Symbol,Any}(), target=nothing)
    _sb_ranef_cols_dispatch!(cols, data, stmts, t, _sb_ranef_levels(t), gterms;
                             group_idx, term_overrides, target)
end
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(offset)}, gterms=(); kwargs...) =
    error("sbimpl: `offset(...)` is a population-level fixed contribution and cannot appear inside a random-effects term")
# `dar`/`rw`/`cdar` are population-level direct trajectories: their emitters
# require the owning predictor (`target::Symbol`), which the random-effect
# path historically never threaded — so these terms fail here with attribution
# instead of reaching the emitter's `TypeError: ... expected Symbol, got
# Nothing`. A trajectory used as a random-effect design column would read as a
# group-varying amplitude of one shared path, which is not what `(dar(t)|g)`
# spells; per-group trajectories are unbuilt.
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(dar)}, gterms=(); kwargs...) =
    error("sbimpl: `dar(...)` is a population-level direct trajectory and cannot appear inside a random-effects term")
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(rw)}, gterms=(); kwargs...) =
    error("sbimpl: `rw(...)` is a population-level direct trajectory and cannot appear inside a random-effects term")
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(cdar)}, gterms=(); kwargs...) =
    error("sbimpl: `cdar(...)` is a population-level direct trajectory and cannot appear inside a random-effects term")
# An areal field is itself the per-area effect; a spatially varying slope over
# the graph is not built.
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(car)}, gterms=(); kwargs...) =
    error("sbimpl: `car(...)` is a direct areal effect and cannot appear inside a random-effects term; write it as a predictor summand, `mu ~ 1 + car(area; edges=(from, to), type=...)`")
# `a & b` in a random-effects LHS has the columns of the population design.
_sb_ranef_cols!(cols, data, stmts, t::ExprColumn{typeof(&)}, gterms=(); kwargs...) =
    _sb_product_cols!(cols, t, data, stmts)
# A structured term inside the block records its carrier as `:group` scope
# (`_sb_record_term_binding!`), never as an occurrence of the predictor's own
# population term of the same spelling.
_sb_ranef_cols_dispatch!(cols, data, stmts, t, ::Nothing, gterms=();
                         group_idx=nothing, term_overrides=Dict{Symbol,Any}(),
                         target=nothing) =
    _sb_maybe_push_col!(cols, _sb_predictor_col(
        t, data, stmts, gterms; group_idx, term_overrides, target, term_scope=:group))
function _sb_ranef_cols_dispatch!(cols, data, _stmts, t, levels, _gterms=();
                                  group_idx=nothing, term_overrides=nothing,
                                  target=nothing)
    # Single-level factor: `2:n_levels` is empty, so this contributes 0 dummy
    # columns uniformly (no shape special-case) — a `(1 + c | g)` degenerates to
    # intercept-only, matching how the population path drops a K=1 factor.
    _sb_ranef_factor_dummies!(cols, data, t, levels, 2)
end

# The ONE categorical term an intercept-free random-effect LHS codes per level
# (decision `0wfo466`, brms / lme4 semantics: `(0 + c | g)` gives every level of
# `c` its own group-level effect). `_sb_ranef_lowered_terms` decides which term
# that is, with the same `_brm_cellmeans_block` rule the population side uses,
# and wraps it; every consumer of a lowered random-effect term list -- the column
# emitter, the column counter that sizes shared `|ID|` buckets, and
# `ranefcoefnames` -- reads the wrapper, so they cannot disagree.
struct _SBCellMeansTerm
    term::NamedColumn
end

function _sb_ranef_cols!(cols, data, _stmts, t::_SBCellMeansTerm, _gterms=();
                         kwargs...)
    _sb_ranef_factor_dummies!(cols, data, t.term, _sb_ranef_levels(t.term), 1)
end

# Columns `<c>_dummy_<lvl>` for `lvl in first_level:K`: `first_level = 2` is
# treatment coding (level 1 is the reference), `1` is per-level coding.
function _sb_ranef_factor_dummies!(cols, data, t::NamedColumn, levels, first_level::Int)
    # A frozen re-emission (`resample_groups`) keeps the FITTED level set, read
    # off the recorded first dummy, so a frame carrying only some levels still
    # emits every fitted column -- the `_sb_cat_levels_for_emission` rule.
    raw_ref = _sb_factor_replay_ref(levels, name(t))
    frozen = _sb_frozen_preproc_entry(
        data, Symbol(name(t), :_dummy_, first_level), :ranef_factor_dummy, raw_ref)
    fitted_levels = isnothing(frozen) ? _brm_fit_levels(levels) : frozen.const_.levels
    n_levels, idx = length(fitted_levels), _brm_apply_levels(fitted_levels, levels)
    for lvl in first_level:n_levels
        col_name = Symbol(name(t), :_dummy_, lvl)
        data[col_name] = Float64[l == lvl ? 1.0 : 0.0 for l in idx]
        _sb_record_preproc!(data, col_name, PreprocEntry(
            :ranef_factor_dummy,
            (; levels=fitted_levels, level=lvl, n_levels),
            raw_ref, true))
        push!(cols, col_name)
    end
end

# Lower one random-effect LHS (its RAW additive terms, merged across every
# `(… | g)` term of the block) to the term list the emitters consume, wrapping
# the per-level term. Decided on the raw terms: the `factor(...)` lowering drops
# the `cmc=false` opt-out, and an intercept contributed by ANOTHER term of the
# same explicit-ID block (`(1 | p | g) + (0 + c | p | g)`) keeps `c`
# treatment-coded. Separate plain terms have separate coding decisions.
function _sb_ranef_lowered_terms(raw_terms)
    cellmeans_block = _brm_cellmeans_block(raw_terms)
    out = Any[]
    for t in raw_terms
        if !isnothing(cellmeans_block) &&
           _brm_categorical_term_block(t) === cellmeans_block &&
           !_brm_requests_treatment_coding(t)
            push!(out, _SBCellMeansTerm(only(_sb_terms(t))))
            cellmeans_block = nothing
        else
            append!(out, _sb_terms(t))
        end
    end
    out
end

# Collected ranef handling. Shared-ID declarations form one correlated block;
# repeated plain declarations are separated by grouping-address resolution.
# For a remaining plain block we build:
#   Z_<target>_<g> = hcat(<col_1>, <col_2>, ...)   # n x K
# and emit one `~ ranef_correlated(...)` (K >= 2) or `~ ranef_intercept(...)`
# (K == 1, intercept-only) call. Scalar-slope-only blocks (K == 1 but not an
# intercept) also go through ranef_correlated -- the math degenerates gracefully.
# `(... | rhs)` -> walker-side group descriptor. Bare NamedColumn and `gr(g)`
# (no kwargs) both collapse to the inner NamedColumn (plain correlated block);
# `gr(g; by=b)` returns `(group, by)` so the emitter allocates the stratified
# `ranef_correlated_by` block. Also extracts
# brms's `gr(g, id=<sym|str>)`, producing an id Symbol which the caller carries
# alongside the group descriptor to drive cross-formula bucket coalescing.
_sb_id_sym(::Nothing) = nothing
_sb_id_sym(s::Symbol) = s
_sb_id_sym(s::AbstractString) = Symbol(s)
_sb_id_sym(x) = error("sbimpl: `gr(...; id=...)` expects a Symbol or String, got $(typeof(x))")

_sb_normalize_group(g::NamedColumn) = (g, nothing)
_sb_normalize_group(g::MultiMembershipTerm) = (g, nothing)
_sb_normalize_group(g::ExprColumn) = begin
    getf(g) === gr || error("sbimpl: expected NamedColumn or `gr(...)` on RHS of `|`, got `$(getf(g))`",
        _brm_inline_gather_hint(g))
    args = getargs(g); kw = getkwargs(g)
    length(args) == 1 || error("sbimpl: `gr(...)` expects exactly one positional group, got $(length(args))")
    group_raw = args[1]
    group = _as_named_column(group_raw)
    isnothing(group) && error("sbimpl: `gr(...)` expects a NamedColumn group, got $(typeof(group_raw))",
        _brm_inline_gather_hint(group_raw))
    by_raw = get(kw, :by, nothing)
    id_sym = _sb_id_sym(get(kw, :id, nothing))
    by_raw === nothing && return (group, id_sym)
    by = _as_named_column(by_raw)
    isnothing(by) && error("sbimpl: `gr(...; by=...)` expects a NamedColumn for `by`, got $(typeof(by_raw))",
        _brm_inline_gather_hint(by_raw))
    ((group, by), id_sym)
end
_sb_normalize_group(g) = error("sbimpl: expected NamedColumn or `gr(...)` on RHS of `|`, got $(typeof(g))")

# Walker-side key used to coalesce ran_terms. Plain group -> `Symbol`; stratified
# `gr(g, by=b)` -> `(Symbol, Symbol)` so the two don't accidentally merge.
_sb_group_key(g::NamedColumn) = name(g)
_sb_group_key(g::Tuple{NamedColumn,NamedColumn}) = (name(g[1]), name(g[2]))
_sb_group_key(g::MultiMembershipTerm) =
    (:mm, Tuple(name(x) for x in getargs(g)),
     isnothing(getfield(g, :weights)) ? nothing : Tuple(name(x) for x in getfield(g, :weights)),
     getfield(g, :normalize))

# Normalize `(expr | group)` vs `(expr | id | group)` into (id_sym, lhs, descriptor)
# where id_sym === nothing signals the plain (non-ID'd) case. Surface-level
# `gr(g, id=...)` with a plain `|` likewise produces a non-nothing id_sym.
# `|` rewritten by macro.jl: ExprColumn{|}(lhs, id_sym::Symbol, group) for `|ID|`.
function _sb_ranef_parts(rt::ExprColumn)
    getf(rt) === (|) || error("sbimpl: expected `|` ExprColumn, got `$(getf(rt))`")
    args = getargs(rt)
    if length(args) == 2
        lhs, raw_group = args
        desc, id_sym = _sb_normalize_group(raw_group)
        desc isa MultiMembershipTerm && id_sym !== nothing && error(
            "sbimpl: `mm(...)` cannot be combined with `gr(...; id=...)`; ",
            "multi-membership terms already define one shared coefficient block")
        (id_sym, lhs, desc)
    elseif length(args) == 3
        lhs, id_sym_raw, raw_group = args
        id_sym = _as_symbol(id_sym_raw)
        isnothing(id_sym) && error("sbimpl: `(e | ID | g)` middle must be a Symbol, got $(typeof(id_sym_raw))")
        desc, gr_id_sym = _sb_normalize_group(raw_group)
        gr_id_sym === nothing ||
            error("sbimpl: `(e | ID | g)` cannot also carry `gr(g, id=...)` (got `$gr_id_sym`)")
        (id_sym, lhs, desc)
    else
        error("sbimpl: malformed ranef term, expected 2 or 3 args, got $(length(args))")
    end
end

# Per-group level of `g` -> stratum level of `by`. Errors if any group level
# straddles multiple strata.
_sb_stratum_idx(g_idx::AbstractVector{Int}, b_idx::AbstractVector{Int},
                 gname, bname) =
    _brm_group_strata(g_idx, b_idx, maximum(g_idx), Symbol(gname), Symbol(bname))

function _sb_emit_ranefs!(stmts, data, target::Symbol, ran_terms, summands;
                           id_lookup=_sb_empty_id_lookup(),
                           brmi_key::Symbol=target,
                           cv_groups=Set{Symbol}(),
                           centered_groups=Set{Symbol}(),
                           r2d2_scale=nothing,
                           term_overrides=Dict{Symbol,Any}())
    isempty(ran_terms) && return
    # Partition: ID'd terms route to the pre-emitted shared bucket; repeated
    # plain declarations already have distinct IDs from grouping resolution.
    # The remaining plain terms use the existing `ranef_correlated` block. Bare-
    # NamedColumn and gr-by groups key differently so they never coalesce.
    plain_keys_seen = Any[]
    plain_by_group = Dict{Any, Vector{Any}}()
    plain_descs = Dict{Any, Any}()
    id_keys_seen = Any[]
    id_terms_by_bucket = Dict{Tuple{Symbol,Any}, Vector{Any}}()
    for rt in ran_terms
        id_sym, lhs, desc = _sb_ranef_parts(rt)
        if id_sym === nothing
            k = _sb_group_key(desc)
            haskey(plain_by_group, k) || (push!(plain_keys_seen, k); plain_by_group[k] = Any[]; plain_descs[k] = desc)
            append!(plain_by_group[k], _brm_additive_terms(lhs))
        else
            k = (id_sym, _sb_group_key(desc))
            haskey(id_terms_by_bucket, k) || (push!(id_keys_seen, k); id_terms_by_bucket[k] = Any[])
            append!(id_terms_by_bucket[k], _brm_additive_terms(lhs))
        end
    end
    # The containers hold RAW terms until here so the per-level decision sees the
    # whole merged block; lower each block exactly once.
    for k in plain_keys_seen
        plain_by_group[k] = _sb_ranef_lowered_terms(plain_by_group[k])
    end
    for k in id_keys_seen
        id_terms_by_bucket[k] = _sb_ranef_lowered_terms(id_terms_by_bucket[k])
    end
    for k in plain_keys_seen
        gterms = plain_by_group[k]
        desc = plain_descs[k]
        isempty(gterms) && error("sbimpl: ranef `(… | $k)` has no terms after dropping `0`")
        _sb_emit_ranef_block!(stmts, data, target, desc, gterms, summands;
                              cv_groups, centered_groups, r2d2_scale, term_overrides,
                              description_predictor=brmi_key)
    end
    # Slices that read one grouping index share one product
    # (`_sb_emit_id_ranef_slices!`), in the order their first bucket appears.
    slices_by_index = Dict{Symbol,Vector{Any}}()
    index_order = Symbol[]
    for k in id_keys_seen
        gterms = id_terms_by_bucket[k]
        isempty(gterms) && error("sbimpl: ranef `(… | $(k[1]) | $(k[2]))` has no terms after dropping `0`")
        # The `|ID|` bucket's shared draws block is emitted in prepass 2, which
        # receives `cv_groups` / `centered_groups` and picks the matching
        # `ranef_correlated_draws{,_cv,_centered}` variant there. Nothing to do
        # here beyond slicing it per sub-formula.
        info = get(id_lookup, (brmi_key, k), nothing)
        info === nothing && error("sbimpl: internal — no pre-emitted bucket for (target=$brmi_key, id=$(k[1]), group=$(k[2]))")
        haskey(slices_by_index, info.idx_name) ||
            (push!(index_order, info.idx_name); slices_by_index[info.idx_name] = Any[])
        push!(slices_by_index[info.idx_name], (info, gterms))
    end
    for idx_name in index_order
        _sb_emit_id_ranef_slices!(stmts, data, target, slices_by_index[idx_name],
                                  summands; term_overrides)
    end
end

# Emit a single ranef block for one normalized group descriptor.
# `cv_groups`: groups whose RE should be sized cv-contagiously (opt-in, for CV
# model artifacts). There is no separate `_cv` submodel -- the SIZE EXPRESSION
# passed here is the whole mechanism: `maximum(<g>_idx)` instead of the data
# scalar `n_<g>` carries the taint from `maybecv(:<g>_idx)` into the declared
# size and flips the RE to a generated-quantities population re-draw. Empty by
# default. See the cv-contagion note above `ranef_intercept` in this file.
function _sb_emit_ranef_block!(stmts, data, target::Symbol, group::NamedColumn, gterms, summands;
                                cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                r2d2_scale=nothing,
                                term_overrides=Dict{Symbol,Any}(),description_predictor=target)
    g_backing = _as_data_column(parent(group))
    isnothing(g_backing) && error("sbimpl: group `$(name(group))` must be a raw data column")
    g = name(group)
    is_cv = g in cv_groups
    is_centered = g in centered_groups
    n_levels, g_idx = _brm_level_index(parent(g_backing))
    idx_name = Symbol(g, :_idx)
    n_name   = Symbol(:n_, g)
    _sb_set_group_index_datum!(data, idx_name, g_idx, g)
    _sb_set_group_index_datum!(data, n_name, n_levels, g)
    _sb_record_group_index!(data, idx_name, n_name, g, parent(g_backing))
    r_name = Symbol(:r_, target, :_, g)
    single_margin_family = nothing
    # The size expression the non-centered submodels are given. Bound to a named
    # local in the cv case so it appears once as `int <r>_n_g = max(<g>_idx);`
    # rather than being inlined into every declaration -- same shape as
    # `_sb_emit_id_bucket_sampling!`.
    n_groups_expr = n_name
    if is_cv
        n_groups_expr = Symbol(r_name, :_n_g)
        push!(stmts, :($n_groups_expr = maximum($idx_name)))
    end
    if !isnothing(r2d2_scale)
        # Derived residual scale. cv / centered are refused for the same reason
        # as in `_sb_emit_id_bucket_sampling!`: both interact with a derived
        # scale in ways nobody has designed, so they fail loudly rather than
        # silently sampling something else.
        is_cv && error(
            "sbimpl: group `$g` is in `cv_groups` and also carries an `r2d2` " *
            "decomposition; the cv re-draw path for a derived residual scale " *
            "is not implemented")
        is_centered && error(
            "sbimpl: group `$g` is in `centered_groups` and also carries an " *
            "`r2d2` decomposition; the centered path for a derived residual " *
            "scale is not implemented")
        length(gterms) == 1 && gterms[1] === 1 || error(
            "sbimpl: `r2d2` currently requires the random effect playing the " *
            "residual role to be a single intercept — `(1 | $g)`. Predictor " *
            "`$target` has $(length(gterms)) random-effect terms on `$g`, and " *
            "splitting the derived residual variance `(1 - R2) * tau_bsv^2` " *
            "among several margins needs a second simplex that the flat " *
            "decomposition does not build.")
        scale_name = Symbol(r_name, :_r2d2_scale)
        push!(stmts, :($scale_name = $r2d2_scale))
        push!(stmts, :($r_name ~ ranef_intercept_r2d2(;
            group_idx=$idx_name, n_groups=$n_groups_expr, scale=$scale_name)))
        _sb_record_binding!(data,r_name,:random_effect,g;
            predictor=description_predictor,columns=(:Intercept,))
        push!(summands, r_name)
        return
    end
    if length(gterms) == 1 && gterms[1] === 1
        # (1 | g) fast/equivalent path -- stays on ranef_intercept so the
        # emitted Stan matches existing sb.3 smoke tests bit for bit.
        if is_centered
            push!(stmts, :($r_name ~ ranef_intercept_centered(; group_idx=$idx_name, n_groups=$n_name)))
        else
            push!(stmts, :($r_name ~ ranef_intercept(; group_idx=$idx_name, n_groups=$n_groups_expr)))
        end
    else
        col_exprs = Any[]
        for t in gterms
            _sb_ranef_cols!(col_exprs, data, stmts, t, gterms;
                            group_idx=idx_name, term_overrides, target)
        end
        if isempty(col_exprs)
            # Every slope term degenerated to zero columns (e.g. `(0 + c | g)`
            # with `c` single-level): the block spans no coefficients and is a
            # no-op. Emit no Z / correlated draw and add no summand — an empty
            # `hcat()` has no traceable shape (StanBlocks cannot type it), and a
            # zero-column random effect contributes nothing. One uniform
            # emission: the block degenerates rather than erroring.
            return
        end
        Z_name = Symbol(:Z_, target, :_, g)
        push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
        if length(gterms) == 1 && length(col_exprs) == 1 && !is_centered
            push!(stmts, :($r_name ~ ranef_slope(;
                Z=$Z_name, group_idx=$idx_name, n_groups=$n_groups_expr)))
        else
            K = length(col_exprs)
            k_name = Symbol(:n_terms_, target, :_, g)
            data[k_name] = K
            family = is_centered ? :ranef_correlated_centered : :ranef_correlated
            push!(stmts, _sb_ranef_statement(r_name, family,
                Any[Expr(:kw, :Z, Z_name), Expr(:kw, :group_idx, idx_name),
                    Expr(:kw, :n_groups, is_centered ? n_name : n_groups_expr),
                    Expr(:kw, :n_terms, k_name)], K))
            # A one-margin block calls its family's single-margin form.
            K == 1 && (single_margin_family = family)
        end
    end
    _sb_record_binding!(data,r_name,:random_effect,g;predictor=description_predictor,
        family=single_margin_family,
        columns=length(gterms)==1 && gterms[1]===1 ? (:Intercept,) :
            Tuple(c isa Symbol ? c : :Intercept for c in col_exprs))
    push!(summands, r_name)
end

function _sb_emit_ranef_block!(stmts, data, target::Symbol,
                                term::MultiMembershipTerm, gterms, summands;
                                cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                r2d2_scale=nothing,
                                term_overrides=Dict{Symbol,Any}(),description_predictor=target)
    isnothing(r2d2_scale) || error(
        "sbimpl: `r2d2` decompositions over typed `mm(...)` multi-membership " *
        "random effects are not yet supported")
    group_names = _brm_mm_group_names(term)
    cv_hit = intersect(Set(group_names), cv_groups)
    isempty(cv_hit) || error(
        "sbimpl: cv-contagious sizing for `mm(...)` is not yet supported ",
        "(requested membership columns: $(collect(cv_hit)))")
    centered_hit = intersect(Set(group_names), centered_groups)
    isempty(centered_hit) || error(
        "sbimpl: centered parameterization for `mm(...)` is not supported ",
        "(requested membership columns: $(collect(centered_hit))); leave this ",
        "shared block non-centered")

    (; suffix, idx_name, weight_name, n_name, n_obs_name, n_memberships_name) =
        _sb_ensure_group_data!(data, term)

    b_name = Symbol(:b_, target, :_, suffix)
    # An `|ID|` block over the same `mm(...)` call is `b_<id>_<suffix>`
    # (`_sb_id_bucket_suffix`); one whose ID spells this predictor's name
    # would take this block's name.
    _sb_mm_name_taken(data, b_name) && error(
        "sbimpl: predictor `$target` has an ID-less `mm(...)` block and an ",
        "`|$target|` block over the same `mm(...)` call; both would be named ",
        "`$b_name`. Give the `|ID|` a name other than the predictor's")
    r_name = Symbol(:r_, target, :_, suffix)
    single_margin_family = nothing
    if length(gterms) == 1 && gterms[1] === 1
        push!(stmts, :($b_name ~ ranef_intercept_draws(;
            group_idx=$idx_name, n_groups=$n_name)))
        push!(stmts, :($r_name = multi_membership_intercept(
            $b_name, $idx_name, $weight_name, $n_obs_name, $n_memberships_name)))
    else
        col_exprs = Any[]
        for t in gterms
            _sb_ranef_cols!(col_exprs, data, stmts, t, gterms;
                            term_overrides, target)
        end
        Z_name = Symbol(:Z_, target, :_, suffix)
        k_name = Symbol(:n_terms_, target, :_, suffix)
        K = length(col_exprs)
        data[k_name] = K
        push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
        push!(stmts, _sb_ranef_statement(b_name, :ranef_correlated_draws,
            Any[Expr(:kw, :Z, Z_name), Expr(:kw, :group_idx, idx_name),
                Expr(:kw, :n_groups, n_name), Expr(:kw, :n_terms, k_name)], K))
        # A one-margin block calls its family's single-margin form.
        K == 1 && (single_margin_family = :ranef_correlated_draws)
        push!(stmts, :($r_name = multi_membership_correlated(
            $Z_name, $b_name, $idx_name, $weight_name,
            $n_obs_name, $n_memberships_name)))
    end
    _sb_record_binding!(data,b_name,:random_effect,suffix;predictor=description_predictor,
        family=single_margin_family,
        columns=length(gterms)==1 && gterms[1]===1 ? (:Intercept,) :
            Tuple(c isa Symbol ? c : :Intercept for c in col_exprs))
    push!(summands, r_name)
end

# The data of one `mm(...)` call: each row's member level codes and weights
# (row-major, `_sb_prepare_mm`), the joint level count, and the
# `:multi_membership` preprocessing record replay reads. Every block over the
# same call (an ID-less one per predictor, an `|ID|` one) shares these keys.
function _sb_ensure_group_data!(data, term::MultiMembershipTerm)
    group_names = _brm_mm_group_names(term)
    weight_names = _brm_mm_weight_names(term)
    raw_groups = Tuple(begin
        backing = _as_data_column(parent(g))
        isnothing(backing) && error(
            "sbimpl: `mm(...)` group `$(name(g))` must be a raw data column")
        parent(backing)
    end for g in getargs(term))
    raw_weights = if isnothing(getfield(term, :weights))
        nothing
    else
        Tuple(begin
            backing = _as_data_column(parent(w))
            isnothing(backing) && error(
                "sbimpl: `mm(...)` weight `$(name(w))` must be a raw data column")
            parent(backing)
        end for w in getfield(term, :weights))
    end
    prepared = _sb_prepare_mm(raw_groups, raw_weights, getfield(term, :normalize);
                              group_names, weight_names)

    suffix = _brm_mm_suffix(term)
    idx_name = Symbol(suffix, :_idx)
    weight_name = Symbol(suffix, :_weights)
    n_name = Symbol(:n_, suffix)
    n_obs_name = Symbol(:n_obs_, suffix)
    n_memberships_name = Symbol(:n_memberships_, suffix)
    data[idx_name] = prepared.group_idx
    data[weight_name] = prepared.weights
    data[n_name] = length(prepared.levels)
    data[n_obs_name] = prepared.n_obs
    data[n_memberships_name] = prepared.n_memberships
    const_ = (; levels=prepared.levels, weight_key=weight_name,
              n_groups_key=n_name, n_obs_key=n_obs_name,
              n_memberships_key=n_memberships_name,
              normalize=getfield(term, :normalize))
    raw_ref = (; groups=group_names, weights=weight_names)
    _sb_record_preproc!(data, idx_name,
        PreprocEntry(:multi_membership, const_, raw_ref, true))
    (; suffix, idx_name, weight_name, n_name, n_obs_name, n_memberships_name)
end

# Whether an `|ID|` block already holds the name `b_name` (its binding carries
# the ID).
function _sb_mm_name_taken(data, b_name)
    bindings = get(data, _SB_BINDINGS_KEY, nothing)
    isnothing(bindings) && return false
    binding = get(bindings, b_name, nothing)
    !isnothing(binding) && !isnothing(get(binding, :id, nothing))
end

function _sb_emit_ranef_block!(stmts, data, target::Symbol, group::Tuple{NamedColumn,NamedColumn}, gterms, summands;
                                cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                r2d2_scale=nothing,
                                term_overrides=Dict{Symbol,Any}(),description_predictor=target)
    isnothing(r2d2_scale) || error(
        "sbimpl: `r2d2` decompositions over stratified `gr(g, by=b)` random " *
        "effects are not yet supported")
    gcol, bcol = group
    g_backing = _as_data_column(parent(gcol))
    b_backing = _as_data_column(parent(bcol))
    isnothing(g_backing) && error("sbimpl: group `$(name(gcol))` must be a raw data column")
    isnothing(b_backing) && error("sbimpl: `by=$(name(bcol))` must be a raw data column")
    g, b = name(gcol), name(bcol)
    g in centered_groups && error(
        "sbimpl: centered parameterization requested for group `$g`, but `$g` is ",
        "a stratified `gr($g, by=$b)` ranef whose per-group draw goes through the ",
        "native plate `ranef_correlated_by` path (one Cholesky per stratum). The ",
        "centered variants emit a plate over a single shared covariance and have ",
        "no per-stratum form -- not yet supported. Use a plain `(… | $g)` or ",
        "`(… |ID| $g)` ranef, or leave `$g` non-centered.")
    n_groups, g_idx = _brm_level_index(parent(g_backing))
    n_strata, b_idx = _brm_level_index(parent(b_backing))
    stratum_idx = _sb_stratum_idx(g_idx, b_idx, g, b)
    # Block-local names include both `g` and `b` so this block never clashes
    # with a plain `(… | g)` block against the same group column.
    suffix = Symbol(g, :__by__, b)
    idx_name     = Symbol(suffix, :_idx)
    n_name       = Symbol(:n_, suffix)
    n_groups_name = n_name
    if g in cv_groups
        # The group plate's outer size is the cv-tainted surface. The stratum
        # plates size from `n_strata` and therefore remain fitted parameters.
        n_cv_name = Symbol(suffix, :_n_g)
        push!(stmts, :($n_cv_name = maximum($idx_name)))
        n_groups_name = n_cv_name
    end
    s_idx_name   = Symbol(suffix, :_stratum_idx)
    n_strata_nm  = Symbol(:n_strata_, suffix)
    data[idx_name]    = g_idx
    data[n_name]      = n_groups
    data[s_idx_name]  = stratum_idx
    data[n_strata_nm] = n_strata
    _sb_record_group_index!(data, (; idx_name, n_name, s_idx_name,
                                   n_strata_name=n_strata_nm),
                            g, b, parent(g_backing), parent(b_backing), stratum_idx)
    r_name = Symbol(:r_, target, :_, suffix)
    col_exprs = Any[]
    for t in gterms
        _sb_ranef_cols!(col_exprs, data, stmts, t, gterms;
                        group_idx=idx_name, term_overrides, target)
    end
    Z_name = Symbol(:Z_, target, :_, suffix)
    k_name = Symbol(:n_terms_, target, :_, suffix)
    K = length(col_exprs)
    data[k_name] = K
    push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
    push!(stmts, _sb_ranef_statement(r_name, :ranef_correlated_by,
        Any[Expr(:kw, :Z, Z_name), Expr(:kw, :group_idx, idx_name),
            Expr(:kw, :n_groups, n_groups_name), Expr(:kw, :n_terms, k_name),
            Expr(:kw, :stratum_idx, s_idx_name), Expr(:kw, :n_strata, n_strata_nm)], K))
    # A one-margin block calls its family's single-margin form.
    _sb_record_binding!(data,r_name,:random_effect,g;predictor=description_predictor,
        family=K == 1 ? :ranef_correlated_by : nothing,
        columns=Tuple(c isa Symbol ? c : :Intercept for c in col_exprs))
    push!(summands, r_name)
end

# Pre-pass: harvest every `|ID|` ranef across all sub-formulas into one bucket
# per ID. Returns an OrderedDict keyed by `(id_sym, group_key)` of the ID's first
# declaration, carrying `(group_desc, per_target::Vector{Pair{Symbol, Vector}},
# group_descs, level_cor)` in appearance order; `group_descs[i]` is the grouping
# of `per_target[i]`. Plain `(… | ID | g)` terms over different columns share
# one bucket: the columns name levels of one factor, joined by label
# (`_brm_joint_levels`), and each predictor gathers its rows by its own column.
# Non-ID'd ranef terms are left alone for the existing per-target emitter.
function _sb_collect_id_buckets(declarations)
    buckets = OrderedCollections.OrderedDict{Tuple{Symbol,Any}, Any}()
    keys_by_id = Dict{Symbol,Tuple{Symbol,Any}}()
    for declaration in declarations
        declaration.uncorrelated && continue
        id_sym = declaration.id
        id_sym === nothing && continue
        desc = declaration.descriptor
        level_cor = _brm_declaration_level_cor(declaration)
        k = get(keys_by_id, id_sym, nothing)
        if isnothing(k)
            k = keys_by_id[id_sym] = (id_sym, _sb_group_key(desc))
            buckets[k] = (group_desc=desc, per_target=Pair{Symbol,Vector{Any}}[],
                          group_descs=Pair{Symbol,Any}[], level_cor)
        else
            bucket = buckets[k]
            _sb_group_desc_matches(bucket.group_desc, desc) ||
                (bucket.group_desc isa NamedColumn && desc isa NamedColumn) ||
                error("sbimpl: `|$id_sym|` sees conflicting grouping factors " *
                      "($(_sb_group_label(bucket.group_desc)) vs " *
                      "$(_sb_group_label(desc))); one `|ID|` names one block, " *
                      "so give these blocks different IDs")
            for (predictor, seen) in bucket.group_descs
                predictor === declaration.predictor || continue
                _sb_group_desc_matches(seen, desc) || error(
                    "sbimpl: predictor `$predictor` groups its `|$id_sym|` " *
                    "terms by both `$(name(seen))` and `$(name(desc))`; a " *
                    "predictor reads its margins of one block through one " *
                    "grouping column")
            end
            _brm_level_cor_name(bucket.level_cor) === _brm_level_cor_name(level_cor) ||
                error("sbimpl: the terms of `|$id_sym|` name different level " *
                      "correlations; give every one the same `gr(...; cor=...)`")
        end
        push!(buckets[k].per_target,
              declaration.predictor => collect(Any, declaration.effects))
        push!(buckets[k].group_descs, declaration.predictor => desc)
    end
    buckets
end

_sb_group_label(g::NamedColumn) = "`$(name(g))`"
_sb_group_label(g::Tuple{NamedColumn,NamedColumn}) =
    "`gr($(name(g[1])), by=$(name(g[2])))`"
_sb_group_label(g::MultiMembershipTerm) = "`$(_brm_mm_spelling(g))`"
_sb_group_label(g) = repr(g)

# The distinct grouping columns of a collected `|ID|` bucket, in appearance
# order: one for an ordinary block, several when predictors on different row
# sets join one block by label.
_sb_bucket_group_columns(bucket) =
    unique(name, NamedColumn[desc for (_, desc) in bucket.group_descs
                             if desc isa NamedColumn])
_sb_bucket_joins_columns(bucket) = length(_sb_bucket_group_columns(bucket)) > 1

# The key in `buckets` of the bucket that `key` (from another collection over
# the same declarations) names. A plain `|ID|` names one bucket whatever column
# its first declaration in a subset groups by, so collections over different
# predictor subsets are matched by ID; stratified keys carry their grouping.
function _sb_matching_id_bucket_key(buckets, key)
    haskey(buckets, key) && return key
    last(key) isa Symbol || return nothing
    found = [k for k in keys(buckets) if first(k) === first(key) && last(k) isa Symbol]
    isempty(found) ? nothing : only(found)
end

_sb_collect_id_buckets(context::_BRMBackendContext) =
    _sb_collect_id_buckets(context.group_declarations)
Base.@nospecializeinfer _sb_collect_id_buckets(@nospecialize(brmi::BRMI)) =
    _sb_collect_id_buckets(_brm_group_declarations(brmi))

# Expand one collected `|ID|` bucket with the exact ranef-column emitter used
# by Stan lowering. This is the single source of truth for public margin
# addresses: categorical terms therefore expose their emitted dummy-column
# labels, and formula order is preserved across predictors and terms.
# A shared `|ID|` bucket records each declaration's RAW effects. Lower them for
# the sizing pass and for `ranefcoefnames` exactly as `_sb_emit_ranefs!` lowers
# the block it emits: the per-level decision is made on ALL of one predictor's
# effects in the bucket (an intercept declared in a sibling `(1 | ID | g)` keeps
# `(0 + c | ID | g)` treatment-coded), and the first eligible term takes it.
function _sb_bucket_target_terms(bucket)
    merged = Dict{Symbol,Vector{Any}}()
    for (predictor, terms) in bucket.per_target
        append!(get!(merged, predictor, Any[]), terms)
    end
    cellmeans_block = Dict{Symbol,Any}(
        predictor => _brm_cellmeans_block(terms) for (predictor, terms) in merged)
    out = Pair{Symbol,Vector{Any}}[]
    for (predictor, terms) in bucket.per_target
        lowered = Any[]
        for t in terms
            block = cellmeans_block[predictor]
            columns = Any[_sb_replayed_slope(t, column) for column in _sb_terms(t)]
            if !isnothing(block) && _brm_categorical_term_block(t) === block &&
               !_brm_requests_treatment_coding(t)
                push!(lowered, _SBCellMeansTerm(only(columns)))
                cellmeans_block[predictor] = nothing
            else
                append!(lowered, columns)
            end
        end
        push!(out, predictor => lowered)
    end
    out
end

# The column a random slope `term` lowered to. On RKBRMI's frozen replay it
# carries the fit's levels, since the replay's rows can lack one. A text factor
# and a changed reference carry theirs already, and a component's member codes
# name its members.
_sb_replayed_slope(_term, column) = column
function _sb_replayed_slope(term, column::NamedColumn)
    backing = parent(column)
    (isnothing(_brm_frozen_replay()) || !(backing isa DataColumn)) && return column
    raw = parent(backing)
    raw isa Union{_SBLeveledVector,_BRMMemberCodes,AbstractVector{Bool}} && return column
    NamedColumn(name(column), DataColumn(_sb_replayed_slope_values(term, name(column), raw)))
end
_sb_replayed_slope_values(_term, ::Symbol, raw) = raw
_sb_replayed_slope_values(::NamedColumn, source::Symbol, raw::AbstractVector{<:Union{Integer,AbstractString}}) =
    _SBFittedLevels(raw, _brm_predictor_levels(_brm_fit_levels, :levels, source, raw; optional=true))
# `factor(x)` codes the values of an integer-leveled `CategoricalVector`.
function _sb_replayed_slope_values(term::ExprColumn{typeof(factor)}, source::Symbol,
        raw::AbstractVector{<:Integer})
    column = parent(parent(_as_named_column(only(getargs(term)))))
    _SBFittedLevels(raw, _brm_predictor_levels(values -> _brm_fit_levels(_brm_factor_values(values)),
        column isa CA.CategoricalVector ? :factor_levels : :levels, source, column; optional=true))
end
# A bare `CategoricalVector` keeps its declared levels, in their order. The
# program binds the column as given.
function _sb_replayed_slope_values(::NamedColumn, source::Symbol, raw::CA.CategoricalVector)
    levels = map(_sb_level_value, _brm_predictor_levels(_brm_fit_levels, :levels, source, raw;
        optional=true))
    _brm_apply_fitted_levels(levels, raw)
    _SBFittedLevels(raw, levels)
end

# A margin's category comes from the same fitted record that emitted its
# indicator column, never from its spelling or the order rows first appear.
function _sb_ranef_design_margin(predictor, coefficient, preproc)
    entry = get(preproc, coefficient, nothing)
    if !isnothing(entry) && entry.kind === :ranef_factor_dummy
        level = _sb_factor_source_level(entry.raw_ref, entry.const_.levels[entry.const_.level])
        return (; predictor, coefficient, level, source=_sb_factor_block(entry.raw_ref))
    end
    (; predictor, coefficient, level=nothing, source=nothing)
end

# Public labels keep the emitted coefficient. Cross-backend readers also
# need the factor that supplied the level (two columns may share a level).
function _sb_ranef_margin(predictor, coefficient, preproc)
    level = _sb_ranef_design_margin(predictor, coefficient, preproc).level
    (; predictor, coefficient, level)
end

function _sb_id_bucket_margins(bucket; frozen_preproc=nothing, margin=_sb_ranef_margin)
    out = NamedTuple[]
    recorded = Dict{Symbol,PreprocEntry}()
    scratch_data = Dict{Symbol,Any}(_SB_PREPROC_KEY =>
        (isnothing(frozen_preproc) ? recorded : _SBPreprocContext(recorded, frozen_preproc)))
    scratch_stmts = Any[]
    for (predictor, terms) in _sb_bucket_target_terms(bucket)
        for t in terms
            if t isa Integer
                t == 1 || error(
                    "ranefcoefnames: unsupported integer random-effect term `$t`")
                push!(out, margin(predictor, :Intercept, recorded))
                continue
            end
            cols = Any[]
            try
                _sb_ranef_cols!(cols, scratch_data, scratch_stmts, t, terms)
            catch err
                error("ranefcoefnames: cannot resolve random-effect column(s) for " *
                      "predictor `$predictor`: $(sprint(showerror, err))")
            end
            for col in cols
                col isa Symbol || error(
                    "ranefcoefnames: random-effect column for predictor " *
                    "`$predictor` is not symbol-addressable: $(repr(col))")
                push!(out, margin(predictor, col, recorded))
            end
        end
    end
    out
end

"""
    ranefcoefnames(brmi::BRMI, id::Symbol) -> Union{Vector{NamedTuple},Nothing}

Ordered `(predictor, coefficient, level)` records of the marginal SDs in the
shared random-effect block selected by public `|ID|` symbol `id`. The k-th
entry labels the k-th `tau` element emitted by the SBBRMI backend. Categorical
random slopes use the exact dummy-column symbols emitted into the random-effect
design matrix: `<c>_dummy_2 … <c>_dummy_K` under a random intercept, and
`<c>_dummy_1 … <c>_dummy_K` for the first categorical term of an intercept-free
block such as `(0 + c | ID | g)` (every level owns a group-level effect; opt
out with `factor(c; cmc=false)`). Each categorical dummy's `level` is its fitted
category value, preserving its original type. Other columns have `level=nothing`.
The category is distinct from the block's grouping levels. Interaction slopes
(`a & b`) use the exact
emitted `int_…` design-column symbols shared with the population path:
`int_a_x_b` for continuous × continuous, `int_c_x_g_lvl_k` for continuous ×
categorical, `int_g_lvl_j_x_h_lvl_k` for categorical × categorical.

Returns `nothing` when `id` is absent. Reusing one ID with multiple grouping
factors is ambiguous on the public ID-only surface and raises.
"""
function ranefcoefnames(brmi::BRMI, id::Symbol)
    _sb_ranefcoefnames(_sb_collect_id_buckets(brmi), id)
end

function _sb_ranefcoefnames(buckets, id; kwargs...)
    matches = Pair[k => bucket for (k, bucket) in pairs(buckets) if first(k) === id]
    isempty(matches) && return nothing
    length(matches) == 1 || error(
        "ranefcoefnames: `|$id|` identifies $(length(matches)) random-effect " *
        "blocks with different grouping factors; the ID-only address is ambiguous")
    _sb_id_bucket_margins(last(only(matches)); kwargs...)
end

# Resolve formula-level random-effect prior statements onto collected ID
# buckets. The result is keyed exactly like `id_buckets`; entries are present
# only for explicitly configured buckets, preserving default emission byte for
# byte when the formula contains no ranef effect statements.
Base.@nospecializeinfer function _sb_ranef_effect_overrides(@nospecialize(brmi::BRMI), id_buckets;
                                                            frozen_preproc=nothing)
    # `sd(...) ~ r2d2(...)` is a derived-scale prior, not a distribution on a
    # sampled `tau`.  Resolve it in `_sb_ranef_r2d2_overrides`; the ordinary
    # resolver still sees `cor(...)` and every direct-scale SD statement.
    specs = [spec for spec in ranef_effect_priors(brmi)
             if !(spec.class === :sd && spec.family === r2d2)]
    isempty(specs) && return Dict{Tuple{Symbol,Any},NamedTuple}()
    margins = Dict{Tuple{Symbol,Any},Any}()
    for (key, bucket) in id_buckets
        margins[key] = _sb_id_bucket_margins(bucket; frozen_preproc)
    end
    resolved = _brm_resolve_ranef_effect_overrides(
        specs, margins; prefix="sbimpl")
    Dict{Tuple{Symbol,Any},NamedTuple}(key => value
        for (key, value) in resolved)
end

# ---- random-effect R2D2M2 variance decomposition --------------------------
#
# `sd(...) ~ r2d2(...)` is the partial-R2D2M2 spelling for a shared random-
# effect covariance block.  A block-wide address creates one global R² and one
# Dirichlet allocation across every selected marginal scale.  More-specific
# statements may replace only a margin's observation/reference scale:
#
#   sd(:, p)       ~ r2d2(mean_R2=.5, prec_R2=2,
#                          reference_scale=sigma_pk)
#   sd(qt_base, p) ~ r2d2(reference_scale=sigma_qt)
#
# With no block-wide statement, each addressed subset is its own decomposition;
# a one-margin subset has `simplex[1]` and therefore reduces exactly to an ICC
# prior.  Unaddressed margins retain an independent half-standard-Normal scale.
# Correlation remains a separate `cor(:, p) ~ LKJCholesky(K, eta)` prior.

function _sb_ranef_r2d2_reference(spec, spelling; required=true)
    if !haskey(spec.keywords, :reference_scale)
        # The joint latent form (`include=`) samples an omitted margin
        # reference; the plain R2D2M2 form has no such fallback because its
        # reference IS the observation scale the allocation is measured in.
        required || return nothing
        error("sbimpl: `$spelling ~ r2d2(...)` requires `reference_scale=`; " *
              "use the observation/residual SD whose variance defines R²")
    end
    value = _sb_effect_prior_arg(spec.keywords.reference_scale)
    if value isa Real
        isfinite(value) && value > 0 || error(
            "sbimpl: `$spelling` reference_scale must be finite and strictly " *
            "positive, got $value")
        return Float64(value)
    end
    value isa Symbol || error(
        "sbimpl: `$spelling` reference_scale must be a positive numeric " *
        "formula constant or an already-declared sampled scalar parameter, " *
        "got $(repr(value))")
    value
end

# `include=` on the block-wide statement widens the block's ONE R²/Dirichlet
# allocation to population components of every linear predictor slicing the
# block (the joint R2D2M2 budget). Members: `:population` (non-intercept
# `beta_pop` columns), `:contrasts` (categorical treatment-contrast
# coefficients); `:ranef` names the margins, which are always allocated and may
# be listed for readability only. Symbol keywords reach the backend as plain
# Symbols and symbol tuples as Julia tuples (exactly like `hsgp(cov=:exp_quad)`
# and `t2(basis=(:cr, :cr))`), so no parser change is involved.
const _SB_R2D2_INCLUDE = (:population, :contrasts, :ranef)

function _sb_ranef_r2d2_include(spec, spelling)
    haskey(spec.keywords, :include) || return nothing
    raw = spec.keywords.include
    members = raw isa Symbol ? Symbol[raw] :
        (raw isa Tuple || raw isa AbstractVector) && all(m -> m isa Symbol, raw) ?
            Symbol[raw...] :
        error("sbimpl: `$spelling ~ r2d2(include=...)` expects a Symbol or a " *
              "tuple of Symbols drawn from $(join(_SB_R2D2_INCLUDE, ", ")), " *
              "got $(repr(raw))")
    isempty(members) && error(
        "sbimpl: `$spelling ~ r2d2(include=...)` names no component; use " *
        "$(join(_SB_R2D2_INCLUDE, ", "))")
    for m in members
        m in _SB_R2D2_INCLUDE || error(
            "sbimpl: unknown `include=` member `$m` for `$spelling`; supported " *
            "members are $(join(_SB_R2D2_INCLUDE, ", "))")
    end
    length(unique(members)) == length(members) || error(
        "sbimpl: duplicate `include=` member for `$spelling`")
    population = :population in members
    contrasts = :contrasts in members
    (population || contrasts) || error(
        "sbimpl: `$spelling ~ r2d2(include=...)` names no population " *
        "component; the block's margins are always allocated. Add " *
        "`:population` and/or `:contrasts`, or drop `include=` for the plain " *
        "R2D2M2 form.")
    (; population, contrasts)
end

function _sb_ranef_r2d2_config(spec, spelling; override_only=false,
                               block_wide=false)
    isempty(spec.arguments) || error(
        "sbimpl: `$spelling ~ r2d2(...)` takes keyword arguments only")
    known = (:R2, :mean_R2, :prec_R2, :alpha, :concentration,
             :reference_scale, :include)
    for key in keys(spec.keywords)
        key in known || error(
            "sbimpl: unknown r2d2 keyword `$key` for `$spelling`; supported " *
            "keywords are $(join(known, ", "))")
    end
    include = _sb_ranef_r2d2_include(spec, spelling)
    if override_only
        isnothing(include) || error(
            "sbimpl: a margin-specific `$spelling ~ r2d2(...)` under a " *
            "block-wide decomposition may override only `reference_scale`; " *
            "`include=` belongs on the block-wide `sd(:, $(spec.id))` statement")
        reference = _sb_ranef_r2d2_reference(spec, spelling)
        extras = [key for key in keys(spec.keywords)
                  if key !== :reference_scale]
        isempty(extras) || error(
            "sbimpl: a margin-specific `$spelling ~ r2d2(...)` under a " *
            "block-wide decomposition may override only `reference_scale`; " *
            "the block owns one global R² and concentration")
        return (; reference)
    end
    (isnothing(include) || block_wide) || error(
        "sbimpl: `$spelling ~ r2d2(include=...)` is the joint block-wide " *
        "budget and requires the block-wide address `sd(:, $(spec.id))`; a " *
        "per-margin ICC statement decomposes nothing but its own margins")
    # With `include=` an omitted margin reference is sampled (the allocation is
    # of LATENT between-group variation, so no observation scale defines it);
    # the plain R2D2M2 form keeps its mandatory observation reference.
    reference = _sb_ranef_r2d2_reference(spec, spelling;
                                         required=isnothing(include))

    has_prior = haskey(spec.keywords, :R2)
    has_moments = haskey(spec.keywords, :mean_R2) ||
                  haskey(spec.keywords, :prec_R2)
    has_prior && has_moments && error(
        "sbimpl: `$spelling ~ r2d2(...)` must use either `R2=<prior>` or " *
        "`mean_R2=`/`prec_R2=`, not both")
    if has_prior
        r2_prior = _brm_r2d2_prior(spec.keywords.R2, spelling)
    else
        mean_r2 = get(spec.keywords, :mean_R2, 0.5)
        prec_r2 = get(spec.keywords, :prec_R2, 2.0)
        mean_r2 isa Real && isfinite(mean_r2) && 0 < mean_r2 < 1 || error(
            "sbimpl: `$spelling` mean_R2 must be a finite number strictly " *
            "between zero and one, got $(repr(mean_r2))")
        prec_r2 isa Real && isfinite(prec_r2) && prec_r2 > 0 || error(
            "sbimpl: `$spelling` prec_R2 must be finite and strictly positive, " *
            "got $(repr(prec_r2))")
        r2_a = Float64(mean_r2 * prec_r2)
        r2_b = Float64((1 - mean_r2) * prec_r2)
        r2_prior = ExprColumn(Beta, r2_a, r2_b)
    end
    haskey(spec.keywords, :alpha) &&
        haskey(spec.keywords, :concentration) && error(
            "sbimpl: `$spelling ~ r2d2(...)` accepts either `alpha=` or " *
            "`concentration=`, not both")
    raw_alpha = get(spec.keywords, :alpha,
                    get(spec.keywords, :concentration, 1.0))
    alpha = _sb_r2d2_positive(raw_alpha, "concentration", spelling)
    (; reference, r2_prior, alpha, include)
end

# Resolve the population components a joint block-wide decomposition claims:
# for every linear predictor slicing `|id|`, its non-intercept `beta_pop`
# columns (`:population`) and its categorical contrast blocks (`:contrasts`),
# each assigned GLOBAL simplex positions after the block's margins. A
# predictor's population components take the reference of its own margin --
# its `Intercept` margin, or its single margin -- because a coefficient's
# explained variance `beta^2 * Var(x)` and the margin's unexplained variance
# live on that predictor's latent scale. Explicit per-column `effect(lp, coef)
# ~ Normal(...)` and `effect(lp, categorical) ~ Normal(...)` statements inside
# the scope are REFUSED: under one joint budget an override would silently
# pull that coefficient out of the simplex (snag `sbimpl-r2d2-expl-33fca9c1`
# is the whole-predictor form's silent version of exactly that), so the
# statement has to say which prior it means. Intercepts stay outside and keep
# their ordinary or explicitly overridden prior.
function _sb_ranef_r2d2_joint(brmi::BRMI, id, margins, include, effect_overrides;
                              frozen_preproc=nothing)
    n_margins = length(margins)
    lps = unique(Symbol[m.predictor for m in margins])
    whole = Set{Symbol}(spec.predictor for spec in r2d2_priors(brmi)
                        if !isnothing(spec.predictor))
    predictors = OrderedCollections.OrderedDict{Symbol,NamedTuple}()
    cursor = n_margins
    for lp in lps
        lp in whole && error(
            "sbimpl: `sd(:, $id) ~ r2d2(...; include=...)` allocates the " *
            "population coefficients of `$lp`, which already carry a " *
            "whole-predictor `effect($lp, :) ~ r2d2(...)` decomposition; " *
            "choose one variance allocation for `$lp`")
        hits = findall(m -> m.predictor === lp, margins)
        intercept = findfirst(i -> margins[i].coefficient === :Intercept, hits)
        ref_index = !isnothing(intercept) ? hits[intercept] :
            length(hits) == 1 ? only(hits) : nothing
        layout = try
            _sb_coefficient_layout(brmi, lp; frozen_preproc)
        catch err
            error("sbimpl: `sd(:, $id) ~ r2d2(...; include=...)` cannot " *
                  "resolve the population columns of `$lp`: " *
                  "$(sprint(showerror, err))")
        end
        labels = something(_sb_layout_labels(layout), Symbol[])
        share_idx = zeros(Int, length(labels))
        n_shares = 0
        if include.population
            col_overrides = _sb_pop_effect_overrides(effect_overrides, lp)
            for (i, label) in pairs(labels)
                label === :Intercept && continue
                isnothing(col_overrides) || isnothing(col_overrides[i]) || error(
                    "sbimpl: `effect($lp, $label) ~ Normal(...)` conflicts with " *
                    "the joint decomposition `sd(:, $id) ~ r2d2(...; include=...)`, " *
                    "which owns every non-intercept population coefficient of " *
                    "`$lp`; drop the override, or leave `$lp` out of `|$id|`")
                cursor += 1
                n_shares += 1
                share_idx[i] = cursor
            end
        end
        cats = NamedTuple[]
        if include.contrasts
            entries = _sb_layout_cats(layout)
            cat_overrides = _sb_cat_effect_overrides(effect_overrides, lp)
            for e in (isnothing(entries) ? NamedTuple[] : entries)
                haskey(cat_overrides, e.emitted) && error(
                    "sbimpl: `effect($lp, $(e.address)) ~ Normal(...)` conflicts " *
                    "with the joint decomposition `sd(:, $id) ~ r2d2(...; " *
                    "include=...)`, which owns the contrast coefficients of " *
                    "`$lp`; drop the override, or leave `:contrasts` out of " *
                    "`include=`")
                # The shares are allocated over treatment contrasts; a
                # cell-mean block has none (`_sb_emit_cat_cells!`).
                e.cellmeans && error(
                    "sbimpl: `sd(:, $id) ~ r2d2(...; include=...)` decomposes the " *
                    "treatment contrasts of `$lp`, but `$(e.address)` is cell-mean " *
                    "coded there (`$lp` has no intercept). Give `$lp` an intercept, " *
                    "keep the factor treatment-coded with `factor($(e.address); " *
                    "cmc=false)`, or leave `:contrasts` out of `include=`")
                n_contrasts = e.n_levels - 1
                push!(cats, (; emitted=e.emitted, address=e.address,
                              n_contrasts, phi_start=cursor))
                cursor += n_contrasts
            end
        end
        if isnothing(ref_index)
            # Only an allocated coefficient is measured against a margin.
            n_shares == 0 && isempty(cats) && continue
            error("sbimpl: `sd(:, $id) ~ r2d2(...; include=...)` cannot pick a " *
                  "reference margin for the population coefficients of `$lp`: " *
                  "it contributes $(length(hits)) margins to `|$id|` and none " *
                  "is its intercept")
        end
        predictors[lp] = (; labels, share_idx, n_shares, ref_index, cats)
    end
    (; predictors, n_extra=cursor - n_margins)
end

Base.@nospecializeinfer function _sb_ranef_r2d2_overrides(@nospecialize(brmi::BRMI), id_buckets,
                                  effect_overrides=Dict{Symbol,Any}();
                                  frozen_preproc=nothing)
    all_specs = ranef_effect_priors(brmi)
    specs = [spec for spec in all_specs
             if spec.class === :sd && spec.family === r2d2]
    isempty(specs) && return Dict{Tuple{Symbol,Any},NamedTuple}()

    out = Dict{Tuple{Symbol,Any},NamedTuple}()
    for id in unique(spec.id for spec in specs)
        matches = [key for key in keys(id_buckets) if first(key) === id]
        isempty(matches) && error(
            "sbimpl: `sd(:, $id) ~ r2d2(...)` matches no shared `|$id|` " *
            "random-effect block")
        length(matches) == 1 || error(
            "sbimpl: public `|$id|` addresses $(length(matches)) blocks with " *
            "different grouping factors; use a unique ID")
        key = only(matches)
        bucket = id_buckets[key]
        bucket.group_desc isa Tuple && error(
            "sbimpl: `sd(...) ~ r2d2(...)` for stratified `|$id| " *
            "gr(..., by=...)` buckets is not yet supported")
        bucket.group_desc isa MultiMembershipTerm && error(
            "sbimpl: `sd(...) ~ r2d2(...)` for the multi-membership `|$id|` " *
            "block $(_sb_group_label(bucket.group_desc)) is not yet supported")
        margins = _sb_id_bucket_margins(bucket; frozen_preproc)
        id_specs = [spec for spec in specs if spec.id === id]
        direct_sd = [spec for spec in all_specs
                     if spec.id === id && spec.class === :sd &&
                        spec.family !== r2d2]
        isempty(direct_sd) || error(
            "sbimpl: `|$id|` mixes `sd(...) ~ r2d2(...)` with a direct-scale " *
            "SD prior. R2D2 derives the addressed marginal scales; keep direct " *
            "SD priors on a different block or leave unaddressed margins at " *
            "their default half-Normal prior.")

        block_specs = [spec for spec in id_specs
                       if isnothing(spec.predictor) &&
                          isnothing(spec.coefficient)]
        length(block_specs) <= 1 || error(
            "sbimpl: duplicate block-wide `sd(:, $id) ~ r2d2(...)` statements")
        groups = NamedTuple[]
        joint = nothing
        if !isempty(block_specs)
            base_spec = only(block_specs)
            base = _sb_ranef_r2d2_config(
                base_spec, _brm_ranef_sd_spelling(base_spec); block_wide=true)
            # `Any` on purpose: a constant block reference (`Float64`) and a
            # sampled per-margin override (`Symbol`) legitimately coexist, and
            # under `include=` an omitted reference is `nothing` until the
            # emitter samples it.
            references = Any[base.reference for _ in margins]
            claims = Dict{Int,Int}()
            for spec in id_specs
                spec === base_spec && continue
                spelling = _brm_ranef_sd_spelling(spec)
                override = _sb_ranef_r2d2_config(
                    spec, spelling; override_only=true)
                claim = _brm_ranef_margin_claim(spec, margins; prefix="sbimpl")
                isnothing(claim) && error(
                    "sbimpl: duplicate block-wide R2D2 statement for `|$id|`")
                indices, rank = claim
                for index in indices
                    held = get(claims, index, -1)
                    rank == held && error(
                        "sbimpl: two R2D2 reference-scale statements are equally " *
                        "specific for margin $(margins[index]) of `|$id|`")
                    if rank > held
                        references[index] = override.reference
                        claims[index] = rank
                    end
                end
            end
            if !isnothing(base.include)
                joint = _sb_ranef_r2d2_joint(brmi, id, margins, base.include,
                                             effect_overrides; frozen_preproc)
            end
            push!(groups, (; indices=collect(eachindex(margins)), references,
                            r2_prior=base.r2_prior,
                            alpha=base.alpha,
                            n_extra=isnothing(joint) ? 0 : joint.n_extra))
        else
            claimed = Dict{Int,String}()
            for spec in id_specs
                spelling = _brm_ranef_sd_spelling(spec)
                config = _sb_ranef_r2d2_config(spec, spelling)
                claim = _brm_ranef_margin_claim(spec, margins; prefix="sbimpl")
                isnothing(claim) && error(
                    "sbimpl: internal block-wide R2D2 resolution error for `$spelling`")
                indices, _ = claim
                for index in indices
                    haskey(claimed, index) && error(
                        "sbimpl: `$spelling` overlaps $(claimed[index]) on " *
                        "margin $(margins[index]) of `|$id|`")
                    claimed[index] = spelling
                end
                push!(groups, (; indices=collect(indices),
                                references=Any[config.reference
                                               for _ in indices],
                                r2_prior=config.r2_prior,
                                alpha=config.alpha, n_extra=0))
            end
        end
        references = unique(Symbol[ref for group in groups
                                   for ref in group.references
                                   if ref isa Symbol])
        out[key] = (; margins, groups, references, joint)
    end
    out
end

# `joint_out` receives, per scoped linear predictor, the emission-ready claim
# of a joint block-wide decomposition on that predictor's population columns
# and contrast blocks (`_sb_ranef_r2d2_joint`). The per-target emitter reads
# it through the threaded `r2d2.joint` bundle; the plain R2D2M2 form leaves it
# empty, so every other predictor's emission is untouched.
function _sb_emit_ranef_r2d2_tau!(stmts, data, bucket_name, n_terms,
                                   decomposition;
                                   joint_out=Dict{Symbol,NamedTuple}(),
                                   description_block=nothing)
    tau = Any[nothing for _ in 1:n_terms]
    joint = decomposition.joint
    for (group_index, group) in enumerate(decomposition.groups)
        stem = Symbol(bucket_name, :_r2d2_, group_index)
        r2_name = Symbol(stem, :_R2)
        phi_name = Symbol(stem, :_phi)
        alpha_name = Symbol(stem, :_alpha)
        n_phi = length(group.indices) + group.n_extra
        push!(stmts, _sb_r2d2_prior_statement(r2_name, group.r2_prior))
        data[alpha_name] = fill(group.alpha, n_phi)
        _sb_record_static!(data, alpha_name)
        push!(stmts, :($phi_name ~ dirichlet($alpha_name)))
        refs = Any[]
        for (local_index, margin_index) in enumerate(group.indices)
            ref = group.references[local_index]
            if isnothing(ref)
                # Joint latent form with no reference for this margin: the
                # margin's unexplained scale is a sampled half-standard-normal,
                # the same honest default the whole-predictor form uses for an
                # omitted `tau_bsv` (there is no observed response scale to
                # anchor a latent predictor to).
                ref = Symbol(stem, :_ref_, margin_index)
                push!(stmts, :($ref ~ std_normal(; lower=0.)))
            end
            push!(refs, ref)
            tau[margin_index] = :($ref * sqrt(
                ($phi_name[$local_index] * $r2_name) / (1. - $r2_name)))
        end
        if !isnothing(description_block)
            _sb_record_binding!(data,r2_name,:parameter,r2_name;
                allocation_scheme=(;kind=:r2d2m2,block=description_block,budget=group_index,
                    r2_name,phi_name,n_phi,indices=Tuple(group.indices),references=Tuple(refs)))
        end
        isnothing(joint) && continue
        for (lp, p) in joint.predictors
            ref = refs[findfirst(==(p.ref_index), group.indices)]
            # The shipped `brm_r2d2_scale` computes `sqrt(phi * R2 * tau^2 /
            # varx)`; handing it `ref / sqrt(1 - R2)` as `tau` yields the
            # R2D2M2 scale `ref * sqrt(phi * R2 / ((1 - R2) * varx))`, the
            # exact population-column twin of the margin formula above.
            tau_name = :($ref / sqrt(1. - $r2_name))
            cat_lookup = Dict{Symbol,NamedTuple}(
                c.emitted => (; phi_name, r2_name, tau_expr=tau_name,
                                phi_start=c.phi_start,
                                n_contrasts=c.n_contrasts, n_phi)
                for c in p.cats)
            joint_out[lp] = (; phi_name, r2_name, tau_name, labels=p.labels,
                               share_idx=p.share_idx, n_shares=p.n_shares,
                               n_phi, cat_lookup)
        end
    end
    # A partial per-margin ICC leaves every unaddressed margin on the ordinary
    # half-standard-Normal scale prior.  They are scalars here so the final
    # `tau` can be one fully specified transformed vector without nuisance
    # entries for derived margins.
    for margin_index in eachindex(tau)
        isnothing(tau[margin_index]) || continue
        free_name = _sb_r2d2_free_scale(bucket_name, margin_index)
        push!(stmts, :($free_name ~ std_normal(; lower=0.)))
        tau[margin_index] = free_name
    end
    Expr(:vect, tau...)
end

# The sampled scale of a margin that a partial per-margin ICC leaves unaddressed
# (also read by the coordinate transport).
_sb_r2d2_free_scale(bucket_name, margin_index) =
    Symbol(bucket_name, :_r2d2_free_tau_, margin_index)

# ---- R2D2 whole-predictor variance decomposition ----------------------------
#
# `effect(lp, :) ~ r2d2(...)` puts ONE joint prior on a predictor's population
# columns and its random-effect margins, by splitting a total scale `tau_bsv`
# into an explained part (allocated across columns by a Dirichlet simplex) and
# a residual part (the random effect). Design record: decisions `kx8wkd`
# (nested R2-partition family), `x0ea1e` (`effect(...)` surface), `1bbq22v`
# (scope), `1db6zkr` (all-or-nothing per shared bucket).
#
# The INTERCEPT is deliberately never decomposed: it is a location, not a
# source of explained variance, and its design column is constant so `Var(x_k)`
# would be zero. It keeps the ordinary standard-Normal prior unless an explicit
# `effect(lp, Intercept) ~ Normal(...)` statement overrides it -- which composes,
# because a column carrying its own override is likewise excluded from the
# simplex rather than fought over.

_sb_r2d2_prior_statement(target, prior) =
    _sb_r2d2_prior_statement(target, getf(prior), prior)
function _sb_r2d2_prior_statement(target, _constructor, prior)
    stmts = Any[]
    _sb_emit_prior!(stmts, target, getf(prior), prior) || error(
        "sbimpl: R2 prior for `$target` has no Stan translation")
    _sb_restricted_prior!(_sb_apply_prior_bounds!(only(stmts), prior; lower=0.0, upper=1.0))
end
function _sb_r2d2_prior_statement(target, ::Type{<:Beta}, prior)
    # Stan's beta declaration already has the required unit-interval support.
    # Keeping that default spelling preserves existing generated code and ids.
    isempty(getkwargs(prior)) ||
        return _sb_r2d2_prior_statement(target, nothing, prior)
    stmts = Any[]
    _sb_emit_prior!(stmts, target, getf(prior), prior)
    only(stmts)
end

function _sb_r2d2_positive(x, what, lp)
    x isa Real || error(
        "sbimpl: `r2d2($what = ...)` for `$lp` must be a numeric formula " *
        "constant, got $(repr(x))")
    isfinite(x) && x > 0 || error(
        "sbimpl: `r2d2($what = ...)` for `$lp` must be finite and strictly " *
        "positive, got $x")
    Float64(x)
end

# Resolve every `effect(..., :) ~ r2d2(...)` statement onto its linear
# predictor, decide which population columns take a Dirichlet share, and check
# the shared-bucket all-or-nothing rule. Returns a Dict keyed by predictor; an
# empty Dict when the formula contains no r2d2 statement, which keeps every
# other model's emission byte for byte unchanged.
Base.@nospecializeinfer function _sb_r2d2_overrides(@nospecialize(brmi::BRMI), id_buckets, effect_overrides;
                                                    frozen_preproc=nothing)
    specs = r2d2_priors(brmi)
    isempty(specs) && return Dict{Symbol,NamedTuple}()

    lp_names = _sb_population_names(brmi)

    out = Dict{Symbol,NamedTuple}()
    for spec in specs
        target = spec.predictor
        if isnothing(target)
            isempty(lp_names) && error(
                "sbimpl: `effect(:, :) ~ r2d2(...)` matches no linear predictor " *
                "with population coefficients")
            length(lp_names) == 1 || error(
                "sbimpl: `effect(:, :) ~ r2d2(...)` is ambiguous across linear " *
                "predictors $(join(lp_names, ", ")); use " *
                "`effect(<linear_predictor>, :) ~ r2d2(...)`.")
            target = only(lp_names)
        end
        haskey(out, target) && error(
            "sbimpl: duplicate `r2d2` statement for linear predictor `$target`")

        labels = _sb_popcoefnames(brmi, target; frozen_preproc)
        isnothing(labels) && error(
            "sbimpl: `effect($target, :) ~ r2d2(...)` names no linear predictor " *
            "with population coefficients. Available predictors: " *
            "$(join(lp_names, ", ")).")

        getf(spec.expression) === r2d2 || error(
            "sbimpl: a `Colon` effect address currently supports only the " *
            "`r2d2(...)` family; got `$(spec.family)`")
        isempty(spec.arguments) || error(
            "sbimpl: `r2d2(...)` takes keyword arguments only " *
            "(`R2`, `tau_bsv`, `alpha`); got $(length(spec.arguments)) positional")
        kw = spec.keywords
        known = (:R2, :tau_bsv, :alpha)
        for k in keys(kw)
            k in known || error(
                "sbimpl: unknown `r2d2` keyword `$k` for `$target`; supported " *
                "keywords are $(join(known, ", "))")
        end
        r2_prior = _brm_r2d2_prior(get(kw, :R2, nothing), target)
        alpha = _sb_r2d2_positive(get(kw, :alpha, 1.0), "alpha", target)
        raw_tau = get(kw, :tau_bsv, nothing)
        tau_bsv = isnothing(raw_tau) ? nothing :
                  _sb_r2d2_positive(raw_tau, "tau_bsv", target)

        # Which columns enter the simplex. The intercept never does; neither
        # does a column that already carries its own `effect(lp, coef) ~
        # Normal(...)` statement -- that override wins and the column keeps its
        # own scale, rather than being double-prioried.
        col_overrides = _sb_pop_effect_overrides(effect_overrides, target)
        share_idx = zeros(Int, length(labels))
        n_shares = 0
        excluded = Symbol[]
        for (i, label) in pairs(labels)
            label === :Intercept && continue
            if !isnothing(col_overrides) && !isnothing(col_overrides[i])
                push!(excluded, label)
                continue
            end
            n_shares += 1
            share_idx[i] = n_shares
        end
        # Zero shares is a legitimate no-op ONLY when the predictor has no
        # non-intercept population column at all (`log_ka ~ 1 + (1 | p | g)`,
        # forced into an `r2d2` statement by the all-or-nothing bucket rule,
        # decision `1db6zkr`): nothing to explain, so the random effect keeps
        # the whole `tau_bsv`. When columns EXIST and every one of them was
        # excluded by its own `effect(...) ~ Normal(...)`, the two statements
        # contradict each other -- the user configured a decomposition over
        # columns and simultaneously removed every column from it. Emitting
        # anyway would silently drop `R2`/`phi` and pin the random-effect scale
        # to the bare `tau_bsv` constant with no prior (snag
        # `sbimpl-r2d2-expl-33fca9c1`), so fail closed and name both escapes.
        if n_shares == 0 && !isempty(excluded)
            error(
                "sbimpl: `effect($target, :) ~ r2d2(...)` has nothing to " *
                "allocate: every non-intercept population column of `$target` " *
                "($(join(excluded, ", "))) carries its own explicit " *
                "`effect(...) ~ Normal(...)` statement, and an explicitly " *
                "prioried column is excluded from the Dirichlet allocation. " *
                "Emitting this model would drop `R2`/`phi` entirely and fix " *
                "`$target`'s random-effect scale at the bare `tau_bsv` with no " *
                "prior. Either drop those per-column Normal statements so the " *
                "columns can be allocated, or move the decomposition to the " *
                "random-effect scale with " *
                "`sd($target, <ID>) ~ r2d2(reference_scale=...)` (the " *
                "random-effect R2D2M2/ICC form composes with per-column Normal " *
                "priors; a shared `|ID|` bucket is all-or-nothing, so switch " *
                "the whole bucket).")
        end
        out[target] = (; labels, share_idx, n_shares, alpha, r2_prior, tau_bsv)
    end

    _sb_r2d2_check_buckets(id_buckets, out; frozen_preproc)
    out
end

# Decision `1db6zkr`, all-or-nothing per bucket: within one shared brms `|ID|`
# block a margin's `tau` is either DERIVED for every margin or SAMPLED for every
# margin. A part-derived vector would mean one submodel whose scale is half
# transformed parameter and half free parameter, which is not built -- and a
# partly-decomposed correlated block is statistically odd anyway.
function _sb_r2d2_check_buckets(id_buckets, r2d2_overrides; frozen_preproc=nothing)
    isempty(r2d2_overrides) && return
    for (key, bucket) in id_buckets
        margins = _sb_id_bucket_margins(bucket; frozen_preproc)
        scoped = unique(Symbol[m.predictor for m in margins
                               if haskey(r2d2_overrides, m.predictor)])
        isempty(scoped) && continue
        missing_lps = unique(Symbol[m.predictor for m in margins
                                    if !haskey(r2d2_overrides, m.predictor)])
        isempty(missing_lps) || error(
            "sbimpl: `r2d2` scopes $(join(sort(scoped), ", ")) in the shared " *
            "`|$(first(key))|` random-effect block, but " *
            "$(join(sort(missing_lps), ", ")) also slice that block without an " *
            "`r2d2` statement. Within one shared bucket the decomposition is " *
            "all-or-nothing: give every linear predictor in the bucket its own " *
            "`effect(<lp>, :) ~ r2d2(...)`, or none of them.")
    end
end

# Emit the shared per-predictor R2D2 parameters. This runs BEFORE the `|ID|`
# bucket prepass because a bucket's derived `tau` references `R2` / `tau_bsv`.
# Returns a name table keyed by predictor; `r2_name === nothing` marks the
# degenerate no-covariate case, where there is nothing to allocate and the
# random effect simply keeps the free total scale (decision `1db6zkr`). That
# case is reachable ONLY for a predictor with no non-intercept population
# column at all: `_sb_r2d2_overrides` refuses the other zero-share shape, where
# columns exist but every one was excluded by its own `effect(...) ~ Normal`.
function _sb_emit_r2d2_params!(stmts, data, r2d2_overrides)
    names = Dict{Symbol,NamedTuple}()
    for target in sort!(collect(keys(r2d2_overrides)))
        spec = r2d2_overrides[target]
        r2_name  = Symbol(:r2d2_, target, :_R2)
        tau_name = Symbol(:r2d2_, target, :_tau_bsv)
        phi_name = Symbol(:r2d2_, target, :_phi)
        if isnothing(spec.tau_bsv)
            # No user anchor. A latent per-subject predictor has no observed
            # response to derive a total scale from, so the honest default is a
            # sampled half-standard-normal rather than a fabricated constant.
            push!(stmts, :($tau_name ~ std_normal(; lower=0.)))
        else
            data[tau_name] = spec.tau_bsv
            _sb_record_static!(data, tau_name)
        end
        if spec.n_shares == 0
            names[target] = (; r2_name=nothing, phi_name=nothing, tau_name)
            continue
        end
        push!(stmts, _sb_r2d2_prior_statement(r2_name, spec.r2_prior))
        # No `n_shares == 1` special-case: a one-element simplex emits
        # `simplex[1] $phi_name; $phi_name ~ dirichlet($alpha_name)` uniformly.
        # It is deterministically [1.0] with zero sampler dimensions, so it costs
        # nothing and keeps ONE Sb emission (no count-conditional branch). The
        # `n_shares == 0` case above is a genuine no-op — zero non-intercept
        # columns means no variance to decompose — not a degenerate-shape branch.
        alpha_name = Symbol(:r2d2_, target, :_alpha)
        data[alpha_name] = fill(spec.alpha, spec.n_shares)
        _sb_record_static!(data, alpha_name)
        push!(stmts, :($phi_name ~ dirichlet($alpha_name)))
        names[target] = (; r2_name, phi_name, tau_name)
    end
    names
end

# The residual scale a predictor's random-effect margins take:
# `sqrt((1 - R2) * tau_bsv^2)`, or the bare total scale when the predictor has
# no covariates to explain anything (R2 unused).
_sb_r2d2_resid_scale(nm) = isnothing(nm.r2_name) ? nm.tau_name :
    :(sqrt((1. - $(nm.r2_name)) * $(nm.tau_name)^2))

# The neutral bundle threaded through every emission path. Both Dicts empty
# means "no r2d2 statement in this formula", which every call site tests with
# `haskey(r2d2.overrides, target)` before changing anything it emits.
_sb_empty_r2d2() = (; overrides=Dict{Symbol,NamedTuple}(),
                      names=Dict{Symbol,NamedTuple}(),
                      joint=Dict{Symbol,NamedTuple}())

# Population half of an R2D2-scoped predictor. Every column keeps its position
# in the same `beta_pop` vector the ordinary path emits -- only the SCALE
# changes, and only for columns the simplex covers. Columns it does not cover
# (the intercept; anything with its own `effect(lp, coef) ~ Normal(...)`) keep
# their loc/scale in `beta_loc` / the `fallback` vector, so the two prior
# surfaces compose in one emission instead of fighting over `beta_pop`.
#
# `n_phi` is the length of the simplex `share_idx` indexes into. For the
# whole-predictor form that is the predictor's own share count; the joint
# block-wide form (`sd(:, ID) ~ r2d2(...; include=...)`) hands in ONE global
# simplex shared with the block's margins and the other scoped predictors, so
# the count is the block's component total and `names.tau_name` is the
# margin-reference expression `ref / sqrt(1 - R2)` that turns the shipped
# `sqrt(phi * R2 * tau^2 / varx)` into the R2D2M2 scale
# `ref * sqrt(phi * R2 / ((1 - R2) * varx))`.
function _sb_emit_r2d2_popefs!(stmts, data, target, X_name, pop_name,
                                n_cols, spec, names, overrides;
                                n_phi=spec.n_shares)
    n_cols == length(spec.labels) || error(
        "sbimpl: internal r2d2 alignment error for `$target`: " *
        "$(length(spec.labels)) population labels for $n_cols design columns")
    beta_loc = Any[0.0 for _ in spec.labels]
    fallback = Any[1.0 for _ in spec.labels]
    if !isnothing(overrides)
        for i in eachindex(overrides)
            isnothing(overrides[i]) && continue
            beta_loc[i], fallback[i] = _sb_effect_normal_args(overrides[i])
        end
    end
    share_name = Symbol(:r2d2_, target, :_share_idx)
    fall_name  = Symbol(:r2d2_, target, :_fallback)
    loc_name   = Symbol(:r2d2_, target, :_beta_loc)
    varx_name  = Symbol(:r2d2_, target, :_varx)
    scale_name = Symbol(:r2d2_, target, :_beta_scale)
    data[share_name] = spec.share_idx
    _sb_record_static!(data, share_name)
    fall = _sb_r2d2_prior_vector!(data, fall_name,
                                  map(_sb_r2d2_prior_entry, fallback))
    loc = _sb_r2d2_prior_vector!(data, loc_name,
                                 map(_sb_r2d2_prior_entry, beta_loc))
    push!(stmts, :($varx_name = brm_col_variances(
        $X_name, dims($X_name)[1], dims($X_name)[2])))
    push!(stmts, :($scale_name = brm_r2d2_scale(
        $share_name, $fall, $varx_name, $(names.phi_name),
        $(names.r2_name), $(names.tau_name),
        dims($X_name)[2], $n_phi)))
    push!(stmts, :($pop_name ~ _popefs_normal(;
        X=$X_name, beta_loc=$loc, beta_scale=$scale_name)))
end

# Whether this construction builds a model on its own data: neither a frozen
# re-emission nor a rebuild of a fitted model on other rows (`_SB_REPLAY_KEY`).
_sb_builds_on_own_data(data) =
    !get(data, _SB_REPLAY_KEY, false) && isnothing(_sb_frozen_preproc(data))

# Refuse an R2D2-allocated population column with sample variance 0 on the data
# the model is built on (`_brm_check_r2d2_column_variances`). The shared design
# holds every column's values; without one (a term the shared design surface
# does not materialize) the columns are Stan expressions and are not checked.
function _sb_check_r2d2_variances(data, target, spec, design; joint=false)
    isnothing(design) && return nothing
    _sb_builds_on_own_data(data) || return nothing
    _brm_check_r2d2_column_variances("sbimpl", target, spec.labels, spec.share_idx,
        Any[column.values for column in design.columns]; joint)
end

# The loc/scale vectors of an R2D2 predictor's share-0 columns. An all-numeric
# vector is frozen Stan data, as it always was. An entry naming data -- a
# `constant(...)`, a scalar data field, or an expression over them -- keeps
# the vector a Stan expression instead, so the name stays the ordinary Stan
# data the ordinary population prior path reads, and replays with it.
_sb_r2d2_prior_entry(x::Real) = Float64(x)
_sb_r2d2_prior_entry(x) = x
function _sb_r2d2_prior_vector!(data, name, values::Vector{Float64})
    data[name] = values
    _sb_record_static!(data, name)
    name
end
_sb_r2d2_prior_vector!(data, name, values::AbstractVector) =
    Expr(:vect, values...)

# ---- structured Horseshoe over population coefficients -----------------------
#
# `effect(lp, coef) ~ Horseshoe(...)` gives each addressed `beta_pop` column its
# own draw and local scale. The global scale belongs to the predictor: several
# such columns share one, as on RKBRMI, and a single column is the bare form. The generic
# vector-prior path cannot compose it (a hierarchical prior has no
# `<dist>_lpdf` triad), and StanBlocks rejects hierarchical RHS on indexed
# targets, so each column gets a scalar temporary inside a generated `popefs`
# sibling and `beta_pop` assembles them as a transformed vector. Non-Horseshoe
# siblings keep their own scalar statements (same `_sb_emit_prior!` seam the
# vector path uses), so mixed Normal/Horseshoe predictors just work. v1 scope:
# `beta_pop` columns only; categorical contrast blocks and ranef sd/cor
# addresses fail closed, as does an `r2d2` + Horseshoe combination on one
# predictor.

# Stan-safe infix for a population label inside generated temporaries
# (ASCII-only by construction; the column index prefixes it, so collisions
# across columns are impossible).
function _sb_hs_temp_infix(label)
    chars = Char[]
    for c in String(Symbol(label))
        if ('a' <= c <= 'z') || ('A' <= c <= 'Z') || c == '_' ||
                (!isempty(chars) && '0' <= c <= '9')
            push!(chars, c)
        else
            push!(chars, '_')
        end
    end
    isempty(chars) ? "c" : String(chars)
end

# Structured scales bake into the generated submodel as literals, so model
# values are refused (the bare form allows them; the RK slice-1 mirror
# requires literals everywhere, so this gate is cross-side symmetric).
# A literal's number, or the data field a program reads it from.
function _sb_hs_structured_scale(value, target, key)
    scale = _brm_horseshoe_structured_scale(target, key, value; prefix="sbimpl")
    scale === nothing && error(
        "sbimpl: structured Horseshoe `$target` `$key` must be a numeric constant " *
        "or a data field in v1 (got a model value or expression)")
    scale.source === nothing ? scale.number : (name=scale.source, value=scale.number)
end
_sb_hs_scale_name(scale::Real) = scale
_sb_hs_scale_name(scale::NamedTuple) = scale.name
# The global scale several Horseshoe columns of one predictor share, inside its
# population block.
const _SB_HORSESHOE_TAU = :hs_tau

function _sb_hs_literal_sibling_args!(expr, spelling)
    for arg in getargs(expr)
        isnothing(_brm_numeric_constant(arg)) && error(
            "sbimpl: `$spelling` combines Horseshoe with a sibling prior " *
            "whose arguments are not numeric constants; structured " *
            "Horseshoe bakes sibling priors as literals in v1")
    end
    for (key, value) in pairs(getkwargs(expr))
        isnothing(_brm_numeric_constant(value)) && error(
            "sbimpl: `$spelling` combines Horseshoe with a sibling prior " *
            "whose `$key` is not a numeric constant; structured Horseshoe " *
            "bakes sibling priors as literals in v1")
    end
    nothing
end

Base.@nospecializeinfer function _sb_horseshoe_overrides(@nospecialize(brmi::BRMI), effect_overrides, r2d2_overrides;
                                                         frozen_preproc=nothing)
    for spec in ranef_effect_priors(brmi)
        spec.family === Horseshoe || continue
        spelling = spec.class === :sd ? "sd" : "cor"
        error("sbimpl: `$spelling(...) ~ Horseshoe(...)` is not supported " *
              "in v1 (structured Horseshoe covers population coefficients " *
              "only)")
    end
    out = Dict{Symbol,NamedTuple}()
    for lp in sort!(collect(keys(effect_overrides)))
        pop = _sb_pop_effect_overrides(effect_overrides, lp)
        for (block, value) in _sb_cat_effect_overrides(effect_overrides, lp)
            exprs = value isa AbstractVector ? value : (value,)
            for expr in exprs
                isnothing(expr) && continue
                expr isa ExprColumn && getf(expr) === Horseshoe && error(
                    "sbimpl: `effect($lp, $block) ~ Horseshoe(...)` is not " *
                    "supported in v1 (structured Horseshoe covers " *
                    "`beta_pop` columns; categorical contrast blocks fail " *
                    "closed)")
            end
        end
        isnothing(pop) && continue
        any(expr -> !isnothing(expr) && expr isa ExprColumn &&
                getf(expr) === Horseshoe, pop) || continue
        haskey(r2d2_overrides, lp) && error(
            "sbimpl: predictor `$lp` combines `effect($lp, :) ~ r2d2(...)` " *
            "with `~ Horseshoe(...)`; one predictor takes one structured " *
            "prior in v1 (drop one of them)")
        labels = _sb_popcoefnames(brmi, lp; frozen_preproc)
        isnothing(labels) && error(
            "sbimpl: `effect($lp, ...) ~ Horseshoe(...)` names no linear " *
            "predictor with population coefficients")
        length(pop) == length(labels) || error(
            "sbimpl: internal effect-prior alignment error for `$lp`: " *
            "$(length(pop)) priors for $(length(labels)) population labels")
        hs = Vector{Any}(nothing, length(pop))
        for (i, expr) in pairs(pop)
            isnothing(expr) && continue
            spelling = "effect($lp, $(labels[i]))"
            if expr isa ExprColumn && getf(expr) === Horseshoe
                spec = _brm_horseshoe_spec(spelling, getargs(expr),
                    getkwargs(expr); prefix="sbimpl")
                hs[i] = (_sb_hs_structured_scale(spec.local_scale, spelling, :local_scale),
                    _sb_hs_structured_scale(spec.global_scale, spelling, :global_scale))
            else
                (expr isa ExprColumn && _sb_is_scalar_prior(expr)) || error(
                    "sbimpl: `$spelling` combines Horseshoe with a sibling " *
                    "prior family that has no scalar Stan translation in " *
                    "v1 (got `$(expr isa ExprColumn ? getf(expr) : typeof(expr))`)")
                _sb_hs_literal_sibling_args!(expr, spelling)
            end
        end
        out[lp] = (; labels, hs)
    end
    out
end


function _sb_emit_horseshoe_popefs!(stmts, data, target, X_name, pop_name,
        n_cols, specs, overrides; mod::Module)
    n_cols == length(specs.labels) || error(
        "sbimpl: internal horseshoe alignment error for `$target`: " *
        "$(length(specs.labels)) population labels for $n_cols design columns")
    length(overrides) == length(specs.labels) || error(
        "sbimpl: internal horseshoe alignment error for `$target`: " *
        "$(length(overrides)) priors for $(length(specs.labels)) " *
        "population labels")
    model = _sb_horseshoe_popefs_model(specs, overrides; mod)
    # A scale held in a data field is an input of the submodel.
    fields = Dict{Symbol,Any}(scale.name => scale.value
        for spec in specs.hs if !isnothing(spec) for scale in spec if scale isa NamedTuple)
    foreach(((field, value),) -> _sb_static_level_datum!(data, field, value), fields)
    push!(stmts, Expr(:call, :~, pop_name, Expr(:call, model, Expr(:parameters,
        Expr(:kw, :X, X_name), (Expr(:kw, field, field) for field in sort!(collect(keys(fields))))...))))
end

# ---- group-block prepass (Prepass 2.5) ---------------------------------------
#
# Scan brmi.operations for declaring terms anywhere in the model: a term `f`
# with a `_sb_term_group_block` declaration, appearing EITHER as a whole-RHS
# parameter submodel (`mu ~ f(...)`, like the biomarker family) OR as a predictor summand
# (`y ~ 1 + hsgp(t, by=g)`). Walk the additive terms without coding the
# predictor. In a fit's formula, an unrelated `factor(site)` can still refer
# to the assignment that computed `site`.
# Every declaring summand is its own term INSTANCE — there is no `(key, f)`
# dedup, so N instances of the same term (e.g. `hsgp(t, by=g) + hsgp(s, by=g)`)
# each get collected and allocated their own block. Identical instances on one
# predictor are coalesced later, by `_sb_group_block_plan`. A subsequent emit
# step allocates one block per declared field and builds the lookup.
Base.@nospecializeinfer function _sb_collect_group_block_terms(@nospecialize(brmi::BRMI);
                                                              names_only=false)
    result = Any[]
    for (key, op_nc) in pairs(brmi.operations)
        op = _as_expr_column(parent(op_nc)); isnothing(op) && continue
        getf(op) === (~) || continue
        _, rhs = getargs(op, 2)
        for t in _brm_additive_terms(rhs)
            te = _as_expr_column(t); isnothing(te) && continue
            f = getf(te)
            # The descriptor needs the same block names as the emitter.
            # Its source formula can still spell the fitted basis size as
            # `k=K`. Naming the block needs neither that value nor the basis.
            fields = if names_only && f === hsgp
                _sb_group_block_rhs(te) || continue
                (_sb_hsgp_group_field(te),)
            else
                _brm_structured_fields(_sb_term_group_block(f, te), f)
            end
            isnothing(fields) && continue
            push!(result, (; key, f, rhs_e=te, fields))
        end
    end
    result
end

# Resolve a field's grouping column from its group spec + the term call.
_sb_resolve_group_col(gspec, rhs_e, data) =
    _brm_structured_group_column(gspec, rhs_e, data; prefix="sbimpl")

# Emit the per-group block draw for one field, dispatching on its prior spec.
# Each block is an n_groups × n_per_group matrix referenced by row = group.
_sb_emit_block_draw!(stmts, prior::Symbol, block_name, idx_name, n_name, n_terms_name, suffix) = begin
    if prior === :correlated_normal
        push!(stmts, :($block_name ~ ranef_correlated_draws(;
            group_idx=$idx_name, n_groups=$n_name, n_terms=$n_terms_name)))
    elseif prior === :iid_normal
        flat_name = Symbol(:zflat_, suffix)
        push!(stmts, :($flat_name ~ std_normal(; n=$n_name * $n_terms_name)))
        push!(stmts, :($block_name = to_matrix($flat_name, $n_terms_name, $n_name)'))
    else
        error("sbimpl: unknown structured-latent prior symbol `:$prior` ",
              "(expected :correlated_normal or :iid_normal)")
    end
end
# Element-wise prior over the matrix, reusing the scalar-prior dist-name table.
function _sb_emit_block_draw!(stmts, prior::NamedTuple, block_name, idx_name, n_name, n_terms_name, suffix)
    stan_name = _sb_stan_dist_name(prior.dist)
    isnothing(stan_name) && error(
        "sbimpl: structured-latent prior dist `$(prior.dist)` has no `_sb_stan_dist_name` mapping")
    pos_args = _sb_stan_dist_args(
        prior.dist, map(_sb_prior_arg, get(prior, :args, ())))
    flat_name = Symbol(:zflat_, suffix)
    kw = Any[Expr(:kw, :n, :($n_name * $n_terms_name))]
    haskey(prior, :lower) && push!(kw, Expr(:kw, :lower, prior.lower))
    haskey(prior, :upper) && push!(kw, Expr(:kw, :upper, prior.upper))
    rhs_call = Expr(:call, stan_name, pos_args..., Expr(:parameters, kw...))
    push!(stmts, Expr(:call, :~, flat_name, rhs_call))
    push!(stmts, :($block_name = to_matrix($flat_name, $n_terms_name, $n_name)'))
end
function _sb_emit_block_draw!(stmts, prior::ExprColumn, block_name, idx_name,
                              n_name, n_terms_name, suffix)
    kw = getkwargs(prior)
    declaration = (; dist=getf(prior), args=getargs(prior),
        (key => value for (key, value) in pairs(kw)
         if key in (:lower, :upper))...)
    _sb_emit_block_draw!(stmts, declaration, block_name, idx_name,
                         n_name, n_terms_name, suffix)
end

# The block each declaring term instance draws from: one entry per (instance,
# field) of `gb_terms`, in order. A field's base suffix is `<field>_<gname>`;
# for legacy single-field terms field == nameof(f), and for hsgp the field name
# embeds the axes, so two HSGPs on the same group never collide. Identical
# instances on ONE predictor share the base block; the same field and grouping
# on a later predictor gets its own, `<field>_<predictor>_<gname>` (+ serial
# when that spelling is taken), so every predictor owns independent weights.
# The emitter, the descriptor's ownership pass and adaptive centering all read
# the block names from this one plan.
_sb_group_block_base(fld, rhs_e) = Symbol(fld.name, :_, _brm_structured_group_name(fld.group, rhs_e))
function _sb_group_block_plan(gb_terms)
    first_owner = Dict{Symbol,Symbol}()
    for gb in gb_terms, fld in gb.fields
        get!(first_owner, _sb_group_block_base(fld, gb.rhs_e), gb.key)
    end
    taken = Set{Symbol}(keys(first_owner))
    scoped = Dict{Tuple{Symbol,Symbol},Symbol}()
    plan = NamedTuple[]
    for gb in gb_terms, fld in gb.fields
        base = _sb_group_block_base(fld, gb.rhs_e)
        suffix = first_owner[base] === gb.key ? base : get!(scoped, (gb.key, base)) do
            stem = Symbol(fld.name, :_, gb.key, :_, _brm_structured_group_name(fld.group, gb.rhs_e))
            candidate, serial = stem, 2
            while candidate in taken
                candidate = Symbol(stem, :_, serial)
                serial += 1
            end
            push!(taken, candidate)
            candidate
        end
        push!(plan, (; gb.key, gb.f, gb.rhs_e, field=fld, base, suffix))
    end
    plan
end

# A term whose group block draws a new level's row from the block's own prior,
# so `cv_groups` / `resample_groups` can size it by the levels in the rows: a
# grouped HSGP's standardized basis weights. A consumer structured term keeps
# the data size, and `resample_groups` refuses it.
_sb_group_block_resamples(_f) = false
_sb_group_block_resamples(::typeof(hsgp)) = true

# Allocate one block per planned suffix and return a per-predictor lookup
# Dict{predictor => Dict{base block name => (; block_name, idx_name,
# n_per_group, n_levels, resampled)}}.
# The inner key is the base `b_<field>_<gname>` that `_sb_find_group_block`
# rebuilds from the term call; `block_name` is the block this predictor owns.
# `n_levels` is the level count the term sizes its per-level values by: the
# data scalar `n_<g>`, or for a resampling term over a group in `cv_groups`
# the local `<block>_n_g = maximum(<g>_idx)`, through which the `maybecv` mark
# on the index reaches the block's size and StanBlocks re-draws the block in
# generated quantities, as for an ordinary random-effect block
# (`_sb_emit_id_bucket_sampling!`).
function _sb_emit_group_blocks!(stmts, data, gb_terms; cv_groups=Set{Symbol}())
    lookup = Dict{Symbol, Dict{Symbol, NamedTuple}}()
    allocated = Dict{Symbol, NamedTuple}()
    for (; key, f, rhs_e, field, base, suffix) in _sb_group_block_plan(gb_terms)
        info = get(allocated, suffix, nothing)
        if isnothing(info)
            group_col = _sb_resolve_group_col(field.group, rhs_e, data)
            block_name = Symbol(:b_, suffix)
            n_terms_name = Symbol(:n_terms_, suffix)
            data[n_terms_name] = field.n_per_group
            _sb_record_static!(data, n_terms_name)
            idx_name, n_levels = _sb_ensure_group_data!(data, group_col)
            resampled = _sb_group_block_resamples(f) && group_col isa NamedColumn &&
                name(group_col) in cv_groups
            if resampled
                n_levels = Symbol(block_name, :_n_g)
                push!(stmts, :($n_levels = maximum($idx_name)))
            end
            # A field may draw a fixed number of rows (`n_rows`) instead of one
            # per level; the term still reads the grouping's index.
            n_name = n_levels
            if haskey(field, :n_rows)
                n_name = Symbol(:n_rows_, suffix)
                data[n_name] = field.n_rows
                _sb_record_static!(data, n_name)
            end
            _sb_emit_block_draw!(stmts, field.prior, block_name, idx_name, n_name, n_terms_name, suffix)
            info = allocated[suffix] = (; block_name, idx_name,
                n_per_group=field.n_per_group, n_levels, resampled)
        end
        get!(Dict{Symbol, NamedTuple}, lookup, key)[Symbol(:b_, base)] = info
    end
    lookup
end

# Look up block_info for a declaring term call at emit time, or nothing. Rebuilds
# each field's base block name (via `_brm_structured_group_name`, matching the emit pass) and
# resolves it against the predictor's block-name-keyed lookup. Returns a NamedTuple carrying
# a `fields` map (field-name => per-field info); for single-field terms the lone
# field's keys are also spliced at top level so legacy consumers that destructure
# `(; block_name, idx_name)` keep working.
function _sb_find_group_block(f, rhs_e, group_block_lookup)
    fields = _brm_structured_fields(_sb_term_group_block(f, rhs_e), f)
    isnothing(fields) && return nothing
    fmap = Dict{Symbol,NamedTuple}()
    for fld in fields
        block_name = Symbol(:b_, _sb_group_block_base(fld, rhs_e))
        info = get(group_block_lookup, block_name, nothing)
        isnothing(info) && return nothing
        fmap[fld.name] = info
    end
    isempty(fmap) && return nothing
    first_info = fmap[first(fields).name]
    (; first_info..., fields=fmap)
end

_sb_group_desc_matches(a::NamedColumn, b::NamedColumn) = name(a) === name(b)
_sb_group_desc_matches(a::Tuple{NamedColumn,NamedColumn}, b::Tuple{NamedColumn,NamedColumn}) =
    name(a[1]) === name(b[1]) && name(a[2]) === name(b[2])
# One `mm(...)` call: the same members, weights and normalization.
_sb_group_desc_matches(a::MultiMembershipTerm, b::MultiMembershipTerm) =
    _sb_group_key(a) == _sb_group_key(b)
_sb_group_desc_matches(_, _) = false

# Column count for a ranef term (without emitting). `1` -> 1 (intercept);
# scalar NamedColumn -> 1; categorical NamedColumn -> (n_levels-1); ExprColumn
# submodel terms (mo/s/ar/me) -> 1.
_sb_ranef_term_ncols(t::Int, _) = t == 0 ? 0 : 1
_sb_ranef_term_ncols(t::NamedColumn, _data) = _sb_ranef_named_ncols(_sb_ranef_levels(t))
_sb_ranef_term_ncols(t::_SBCellMeansTerm, _data) =
    _brm_level_index(_sb_ranef_levels(t.term))[1]
_sb_ranef_named_ncols(::Nothing) = 1
_sb_ranef_named_ncols(levels) = _brm_level_index(levels)[1] - 1
# `a & b` has one column per pair of its operands' columns, so the
# shared-`|ID|` bucket pre-sizer counts the columns the emitter will make: it
# later asserts expanded == reserved.
_sb_ranef_term_ncols(t::ExprColumn{typeof(&)}, data) =
    length(_sb_product_cols!(Any[], t, _sb_label_scratch(_sb_frozen_preproc(data)), Any[]))
_sb_ranef_term_ncols(::ExprColumn, _) = 1
_sb_ranef_term_ncols(t, _) = error("sbimpl: unsupported ranef term $(typeof(t)): $t")

# Emit one shared `b_<id>_<g> ~ ranef_correlated_draws(...)` per bucket, compute
# per-target column ranges, stash `group_idx` / `n_groups` / `n_terms_<id>_<g>`
# in `data`, and return the lookup table consumed by `_sb_emit_ranefs!`.
#
# `cv_groups` / `centered_groups` select the `_cv` / `_centered` draws variant
# for a bucket whose grouping factor is opted in. Both are known at `SBBRMI`
# construction, i.e. BEFORE this prepass runs, so there is no ordering obstacle
# to threading them here -- only the plain-group spelling has a variant, and the
# stratified `gr(g, by=b)` bucket still errors (see `_sb_emit_id_bucket_sampling!`).
function _sb_emit_id_buckets!(stmts, data, buckets;
                              cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                              ranef_effect_overrides=Dict{Tuple{Symbol,Any},NamedTuple}(),
                              r2d2_names=Dict{Symbol,NamedTuple}(),
                              ranef_r2d2_overrides=Dict{Tuple{Symbol,Any},NamedTuple}(),
                              r2d2_joint=Dict{Symbol,NamedTuple}(),
                              marginal_targets=nothing, marginal_candidates=nothing,
                              mod::Module=@__MODULE__)
    lookup = _sb_empty_id_lookup()
    for (k, bucket) in pairs(buckets)
        id_sym, _ = k
        desc = bucket.group_desc
        suffix = _sb_id_bucket_suffix(id_sym, desc)
        bucket_name = Symbol(:b_, suffix)
        n_terms_name = Symbol(:n_terms_, suffix)
        cursor = 0
        # A predictor may declare several pieces of the same explicit ID,
        # interleaved with other predictors. Retain the bucket's margin order
        # and collect every column it reads, rather than overwriting its slice.
        per_target_columns = OrderedCollections.OrderedDict{Symbol,Vector{Int}}()
        for (brmi_key, terms) in _sb_bucket_target_terms(bucket)
            if any(t -> t isa _SBCellMeansTerm && _sb_cat_levels(t.term) isa _BRMMemberCodes, terms)
                push!(get!(Set{Symbol}, data, :__brm_collection_buckets__), suffix)
            end
            ncols = sum(_sb_ranef_term_ncols(t, data) for t in terms; init=0)
            ncols > 0 || error("sbimpl: `|$id_sym|` bucket sees empty term list for target `$brmi_key`")
            append!(get!(per_target_columns, brmi_key, Int[]), (cursor+1):(cursor+ncols))
            cursor += ncols
        end
        per_target_ranges = collect(pairs(per_target_columns))
        n_terms_total = cursor
        n_terms_total >= 1 || error("sbimpl: `|$id_sym|` bucket has zero terms")
        data[n_terms_name] = n_terms_total
        _sb_record_static!(data, n_terms_name)
        ranef_effect = get(ranef_effect_overrides, k, nothing)
        # Derived-`tau` vector for an R2D2-scoped bucket. `_sb_r2d2_check_buckets`
        # has already guaranteed all-or-nothing, so either every margin resolves
        # here or none does.
        margins = _sb_id_bucket_margins(bucket; frozen_preproc=_sb_frozen_preproc(data))
        r2d2_tau = nothing
        bucket_r2d2 = get(ranef_r2d2_overrides, k, nothing)
        if !isnothing(bucket_r2d2)
            !isempty(r2d2_names) &&
                all(m -> haskey(r2d2_names, m.predictor), margins) && error(
                    "sbimpl: `|$id_sym|` carries both whole-predictor " *
                    "`effect(..., :) ~ r2d2(...)` and random-effect " *
                    "`sd(...) ~ r2d2(...)` decompositions; choose one " *
                    "variance allocation for the block")
            !isnothing(ranef_effect) && ranef_effect.has_sd && error(
                "sbimpl: `|$id_sym|` carries both an R2D2-derived scale " *
                "(`sd(...) ~ r2d2(...)`) and a direct `sd(...)` statement (a " *
                "sampled prior or a known value); choose one scale definition")
            r2d2_tau = _sb_emit_ranef_r2d2_tau!(
                stmts, data, bucket_name, n_terms_total, bucket_r2d2;
                joint_out=r2d2_joint,description_block=(:random_effect,id_sym,name(desc)))
        elseif !isempty(r2d2_names) &&
           all(m -> haskey(r2d2_names, m.predictor), margins)
            (!isnothing(ranef_effect) && ranef_effect.has_sd) && error(
                "sbimpl: `|$id_sym|` carries both an `r2d2` decomposition and an " *
                "`sd(...)` statement on `$id_sym`. The decomposition " *
                "DERIVES the block's marginal scales, so a sampled SD prior on " *
                "the same block has nothing to apply to; drop one of the two.")
            # One margin per predictor, for the same reason the plain path
            # insists on `(1 | g)`: each predictor contributes exactly one
            # derived residual scale `sqrt((1 - R2) * tau_bsv^2)`, and handing
            # that same scalar to two margins of one predictor would double its
            # random-effect variance instead of partitioning it.
            for m in margins
                count(x -> x.predictor === m.predictor, margins) == 1 || error(
                    "sbimpl: `|$id_sym|` gives predictor `$(m.predictor)` " *
                    "$(count(x -> x.predictor === m.predictor, margins)) " *
                    "random-effect margins, but its `r2d2` decomposition " *
                    "derives a single residual scale. Splitting " *
                    "`(1 - R2) * tau_bsv^2` among several margins needs a " *
                    "second simplex that the flat decomposition does not build.")
            end
            r2d2_tau = Expr(:vect,
                [_sb_r2d2_resid_scale(r2d2_names[m.predictor]) for m in margins]...)
        end
        level_cor = get(bucket, :level_cor, nothing)
        if _sb_bucket_joins_columns(bucket)
            _sb_emit_joint_id_bucket!(stmts, data, lookup, k, bucket, bucket_name,
                n_terms_name, suffix, per_target_ranges; cv_groups, centered_groups,
                ranef_effect, r2d2_tau, mod)
            continue
        end
        # Likelihood-inactive margins (`src/sb_marginal_ranef.jl`): sample only
        # the active margins' marginal block and complete the rest exactly.
        if _sb_marginal_eligible(desc, ranef_effect, r2d2_tau)
            !isnothing(level_cor) && marginal_targets isa AbstractDict &&
                !isnothing(get(marginal_targets, k, nothing)) && error(
                "sbimpl: `|$id_sym|` correlates the levels of `$(name(desc))` " *
                "(`gr(...; cor=...)`), and an omitted response leaves some of its " *
                "margins outside every likelihood; the marginal emission of a " *
                "level-correlated block is not implemented")
            inactive = marginal_targets isa AbstractDict ?
                get(marginal_targets, k, nothing) : nothing
            if !isnothing(inactive)
                split = _sb_emit_marginal_id_bucket!(stmts, data, bucket_name,
                    n_terms_name, desc, per_target_ranges, inactive;
                    cv_groups, centered_groups, ranef_effect, mod)
                for (brmi_key, (carrier, cols)) in split.ranges
                    lookup[(brmi_key, k)] = (; bucket_name=carrier, cols,
                                             split.idx_name, suffix)
                end
                continue
            end
            length(per_target_ranges) >= 2 && !isnothing(marginal_candidates) &&
                push!(marginal_candidates, (; key=k, bucket_name,
                                            ranges=copy(per_target_ranges)))
        end
        idx_name = _sb_emit_id_bucket_sampling!(stmts, data, bucket_name, n_terms_name, desc;
                                                cv_groups, centered_groups, id_sym,
                                                ranef_effect, r2d2_tau, mod,
                                                r2d2_lkj_eta=(isnothing(ranef_effect) ?
                                                    1.0 : ranef_effect.lkj_eta))
        isnothing(level_cor) || _sb_apply_level_correlation!(stmts, data,
            bucket_name, desc, level_cor; id_sym, cv_groups, centered_groups,
            ranef_effect, r2d2_tau)
        if desc isa MultiMembershipTerm
            # `idx_name` is the call's data: its member codes and weights.
            for (brmi_key, cols) in per_target_ranges
                lookup[(brmi_key, k)] = (; bucket_name, cols, idx_name.idx_name,
                                         suffix, mm=idx_name)
            end
            continue
        end
        for (brmi_key, cols) in per_target_ranges
            lookup[(brmi_key, k)] = (; bucket_name, cols, idx_name, suffix)
        end
    end
    lookup
end

# One `|ID|` block over predictors that group their rows by different columns
# (`_sb_collect_id_buckets`): the ordinary draws statement over the columns'
# joint levels, and each predictor's slice gathered through its own column's
# index into them. A model option naming any of the columns (`centered_groups`)
# applies to the whole block, the one block they share.
#
# `cv_groups` (what `resample_groups` re-emits with) naming every column redraws
# the whole block over the labels its columns name, sized by the largest index
# of any column. Naming some of them redraws only the margins their predictors
# read (`joint_level_redraw`): the block stays the fitted one, which the other
# columns' predictors read, and `<block>_new` holds the redrawn labels' effects,
# given their fitted kept margins where the label is a fitted joint level.
#
# Refused until designed: a level correlation (`gr(g; cor=...)`). An omitted
# response keeps the whole block (no marginal split; `src/sb_marginal_ranef.jl`):
# the full block's prior on the unread margins is exact, so the fit is correct
# with the extra dimensions.
function _sb_emit_joint_id_bucket!(stmts, data, lookup, k, bucket, bucket_name,
                                   n_terms_name, suffix, per_target_ranges;
                                   cv_groups, centered_groups, ranef_effect,
                                   r2d2_tau, mod)
    id_sym = first(k)
    columns = _sb_bucket_group_columns(bucket)
    names = Tuple(name.(columns))
    isnothing(get(bucket, :level_cor, nothing)) || error(
        "sbimpl: `|$id_sym|` joins the grouping columns ",
        join(("`$c`" for c in names), ", "), " by label and correlates its levels ",
        "(`gr(...; cor=...)`); a level correlation over joined columns is not implemented")
    group_of = Dict{Symbol,Symbol}(predictor => name(desc)
                                   for (predictor, desc) in bucket.group_descs)
    redrawn = Tuple(c for c in names if c in cv_groups)
    kept = [c for c in columns if !(name(c) in redrawn)]
    redraw = isempty(redrawn) || isempty(kept) ? nothing :
        _sb_joint_redraw_spec(bucket_name, redrawn, group_of, per_target_ranges)
    # The fitted block is addressed through a kept column, whose index codes
    # the fitted joint levels.
    desc = isnothing(redraw) || !(name(bucket.group_desc) in redrawn) ?
        bucket.group_desc : first(kept)
    centered = any(in(centered_groups), names) ?
        union(centered_groups, (name(desc),)) : centered_groups
    idx_names, n_name = _sb_ensure_joint_group_data!(data, columns, id_sym; redraw)
    group_data = (idx_names[name(desc)], n_name)
    cv_size = isempty(redrawn) || !isnothing(redraw) ? nothing :
        _sb_max_index_expr([idx_names[c] for c in names])
    _sb_emit_id_bucket_sampling!(stmts, data, bucket_name, n_terms_name, desc;
        cv_groups=isnothing(redraw) ? cv_groups : setdiff(cv_groups, names),
        centered_groups=centered, id_sym, ranef_effect, r2d2_tau, mod,
        r2d2_lkj_eta=(isnothing(ranef_effect) ? 1.0 : ranef_effect.lkj_eta),
        group_data, cv_size)
    isnothing(redraw) || _sb_emit_joint_redraw!(stmts, bucket_name, n_terms_name,
        n_name, redraw, [idx_names[c] for c in redrawn])
    for (brmi_key, cols) in per_target_ranges
        g = group_of[brmi_key]
        carrier = !isnothing(redraw) && g in redrawn ? redraw.name : bucket_name
        lookup[(brmi_key, (id_sym, g))] =
            (; bucket_name=carrier, cols, idx_name=idx_names[g], suffix)
    end
    nothing
end

# `maximum` of one index, the larger of several.
_sb_max_index_expr(idx_names) = foldl((a, b) -> :(max($a, $b)),
    (:(maximum($i)) for i in idx_names))

# What redrawing the `redrawn` columns of a joined block needs: the margins the
# kept columns' predictors read come first in `order` (`n_kept` of them), and
# the data keys the replay writes.
function _sb_joint_redraw_spec(bucket_name, redrawn, group_of, per_target_ranges)
    kept_cols, redrawn_cols = Int[], Int[]
    for (brmi_key, cols) in per_target_ranges
        append!(group_of[brmi_key] in redrawn ? redrawn_cols : kept_cols, cols)
    end
    redraw_name = Symbol(bucket_name, :_new)
    (; name=redraw_name, columns=redrawn, order=vcat(kept_cols, redrawn_cols),
       n_kept=length(kept_cols),
       keys=(; n=Symbol(:n_, redraw_name), pos=Symbol(redraw_name, :_pos),
             order=Symbol(redraw_name, :_order), n_kept=Symbol(redraw_name, :_n_kept)))
end

# `<block>_new ~ _sb_joint_level_redraw(...)` after the block's own statement,
# reading its scales and correlation factor where the block's family has them:
# a call input (a known value, an R2D2-derived scale) or its own declaration.
function _sb_emit_joint_redraw!(stmts, bucket_name, n_terms_name, n_fitted, redraw,
                                idx_names)
    at = findlast(s -> Meta.isexpr(s, :call) && s.args[1] === :~ &&
                       s.args[2] === bucket_name, stmts)
    isnothing(at) && error(
        "sbimpl: internal — no `$bucket_name ~ ...` statement to redraw levels of")
    inputs = Dict{Symbol,Any}(kw.args[1] => kw.args[2] for kw in
        only(a for a in stmts[at].args[3].args if Meta.isexpr(a, :parameters)).args
        if Meta.isexpr(kw, :kw))
    input(field) = get(inputs, field, Symbol(bucket_name, :_, field))
    n_new = Symbol(redraw.name, :_n_g)
    push!(stmts, :($n_new = $(_sb_max_index_expr(idx_names))))
    kwargs = Any[Expr(:kw, :fitted, bucket_name), Expr(:kw, :tau, input(:tau)),
                 Expr(:kw, :L, input(:L)), Expr(:kw, :n_fitted, n_fitted),
                 Expr(:kw, :fitted_pos, redraw.keys.pos),
                 Expr(:kw, :order, redraw.keys.order),
                 Expr(:kw, :n_kept, redraw.keys.n_kept),
                 Expr(:kw, :group_idx, first(idx_names)), Expr(:kw, :n_groups, n_new),
                 Expr(:kw, :n_terms, n_terms_name)]
    model = if haskey(inputs, :nu)
        append!(kwargs, [Expr(:kw, :w_fit, Symbol(bucket_name, :_w)),
                         Expr(:kw, :nu, inputs[:nu])])
        :_sb_joint_level_redraw_student_t
    else
        :_sb_joint_level_redraw
    end
    # The submodel is a value of the StanBlocks extension, not of BRM.
    push!(stmts, Expr(:call, :~, redraw.name, Expr(:call,
        brm_stan_submodel(model), Expr(:parameters, kwargs...))))
    nothing
end

# Turn the `|ID|` block just emitted as `<bucket> ~ <family>(...)` into its
# level-correlated family (see `_sb_level_correlated_ranef`): the same
# statement, the derived submodel, and the levels' Cholesky factor as
# `L_level`. The binding record keeps its metadata under the derived family and
# names the correlation it reads.
function _sb_apply_level_correlation!(stmts, data, bucket_name, g::NamedColumn,
                                      value; id_sym, cv_groups, centered_groups,
                                      ranef_effect, r2d2_tau)
    gname = name(g)
    what = "gr($gname; cor=$(_brm_level_cor_label(value)))"
    refuse(why) = error(
        "sbimpl: `|$id_sym|` correlates the levels of `$gname` (`$what`), and " *
        "$why; that combination is not implemented")
    gname in cv_groups && refuse("`$gname` is in `cv_groups`")
    gname in centered_groups && refuse("`$gname` is in `centered_groups`")
    !isnothing(ranef_effect) && !isnothing(ranef_effect.dist) &&
        refuse("the block is Student-t (`ranef(...) ~ TDist(...)`)")
    isnothing(r2d2_tau) || refuse("its scales are derived by an `r2d2` decomposition")
    lc = _brm_level_correlation(value; what, prefix="sbimpl")
    _brm_check_level_correlation(lc, data[Symbol(:n_, gname)];
                                 what, group=gname, prefix="sbimpl")
    at = findlast(s -> Meta.isexpr(s, :call) && s.args[1] === :~ &&
                       s.args[2] === bucket_name, stmts)
    isnothing(at) && error(
        "sbimpl: internal — no `$bucket_name ~ ...` statement to correlate")
    call = stmts[at].args[3]
    head = call.args[1]
    bindings = get(data, _SB_BINDINGS_KEY, nothing)
    record = isnothing(bindings) ? nothing : get(bindings, bucket_name, nothing)
    family = !isnothing(record) && !isnothing(record.family) ? record.family : head
    family isa Symbol || error(
        "sbimpl: internal — `$bucket_name` has no recorded random-effect family")
    base = head isa Symbol ? brm_stan_submodel(head) : head
    call.args[1] = _sb_level_correlated_ranef(base, family)
    parameters = only(a for a in call.args if Meta.isexpr(a, :parameters))
    push!(parameters.args, Expr(:kw, :L_level, _sb_level_correlation_factor!(data, lc)))
    metadata = isnothing(record) ? (;) :
        Base.structdiff(record, NamedTuple{(:role, :logical, :family)})
    _sb_record_binding!(data, bucket_name, :random_effect, gname;
        metadata..., family=_sb_level_correlated_family(family),
        level_correlation=lc.name)
    nothing
end

# The Stan value of a level correlation's lower Cholesky factor: the sampled
# `LKJCholesky` declaration by name, or a data factor computed once in Julia
# and replayed frozen, like a known `cor(:, ID) = R`.
# The grouped-HSGP submodel and level arguments of a `cor=`: independent levels
# (no `cor=`), the constant (ICM) correlation, or the frequency-dependent
# multigroup coherence.
_sb_hsgp_level_submodel(::Nothing, iso) = iso ? :_sb_hsgp_by : :_sb_hsgp_by_aniso
_sb_hsgp_level_arguments!(_data, ::Nothing, _term) = (;)
_sb_hsgp_level_submodel(::_BRMLevelCorrelation, iso) =
    iso ? :_sb_hsgp_by_levelcor : :_sb_hsgp_by_aniso_levelcor
_sb_hsgp_level_submodel(::_BRMMultigroupCorrelation, iso) =
    iso ? :_sb_hsgp_by_multigroup : :_sb_hsgp_by_aniso_multigroup
_sb_hsgp_level_arguments!(data, lc::_BRMLevelCorrelation, _term) =
    (; L_level=_sb_level_correlation_factor!(data, lc))
_sb_hsgp_level_arguments!(data, lc::_BRMMultigroupCorrelation, _term) =
    (; L_level=_sb_level_correlation_factor!(data, lc.base),
       tau_level=_sb_multigroup_scale!(data, lc.tau_source, lc.tau))
# A scale held in a data field is read by that name.
_sb_multigroup_scale!(_data, ::Nothing, scale) = scale
_sb_multigroup_scale!(data, source::Symbol, scale) = _sb_static_level_datum!(data, source, scale)
function _sb_hsgp_level_submodel(lc::_BRMMultigroupCoordinates, iso)
    base = Symbol(:_sb_hsgp_by_, iso ? "" : "aniso_", :multigroup_,
                  isempty(lc.positions) ? :coordinates : :inducing)
    isnothing(lc.lambda) ? Symbol(base, :_lambda) : base
end
# The coordinates and the grid geometry they fit are data, computed once in
# Julia and replayed frozen, like a known correlation's factor. Free inducing
# positions are data the same way, or the declared vector parameters by name.
# The grid is named after its term, not its numbers, so one Stan program serves
# every `k` and `c` (user principle `0ikeidi`).
function _sb_hsgp_level_arguments!(data, lc::_BRMMultigroupCoordinates, term)
    stem = Symbol(:multigroup_, join(lc.axes, "_"))
    isempty(lc.positions) || return (;
        coordinates_level=_sb_static_level_datum!(data, Symbol(stem, :_coordinates),
                                                  lc.coordinates),
        positions_level=_sb_multigroup_positions!(data, stem, lc),
        _sb_multigroup_lambda!(data, Symbol(stem, :_inducing_,
            join((p.name for p in lc.positions), "_")), stem, lc)...)
    method = _brm_multigroup_method_code(lc.method)
    center, scale, _ = brm_multigroup_coordinate_grid(lc.coordinates, lc.k, method, lc.c)
    grid = Symbol(term, :_grid)
    (; coordinates_level=_sb_static_level_datum!(data, Symbol(stem, :_coordinates),
                                                 lc.coordinates),
       center_level=_sb_static_level_datum!(data, Symbol(grid, :_center), center),
       scale_level=_sb_static_level_datum!(data, Symbol(grid, :_scale), scale),
       _sb_multigroup_lambda!(data, grid, stem, lc)...,
       k_level=_sb_static_level_datum!(data, Symbol(grid, :_k), lc.k), method_level=method)
end
# The spatial scale: the declared parameter or constant, or the term's own
# prior's location (per coordinates) and lower bound (per approximation).
function _sb_multigroup_lambda!(data, approximation, stem, lc)
    isnothing(lc.lambda) ||
        return (; lambda_level=_sb_multigroup_scale!(data, lc.lambda_source, lc.lambda))
    (; location, lower) = _brm_multigroup_default_lambda(lc)
    (; lambda_location=_sb_static_level_datum!(data, Symbol(stem, :_lambda_location), location),
       lambda_lower=_sb_static_level_datum!(data, Symbol(approximation, :_lambda_lower), lower))
end
# The positions as one points × axes matrix: a data matrix when every axis is
# data, else the axes (data vectors or declared vector parameters) side by side.
function _sb_multigroup_positions!(data, stem, lc)
    names = join((position.name for position in lc.positions), "_")
    all(position -> !isnothing(position.values), lc.positions) &&
        return _sb_static_level_datum!(data, Symbol(stem, :_inducing_, names),
                                       reduce(hcat, (p.values for p in lc.positions)))
    columns = map(lc.positions) do position
        isnothing(position.values) ? position.name :
            _sb_static_level_datum!(data, Symbol(stem, :_inducing_, position.name),
                                    position.values)
    end
    length(columns) == 1 && return :(to_matrix($(only(columns)), $(lc.n_points), 1))
    foldl((a, b) -> :(append_col($a, $b)), columns)
end
function _sb_static_level_datum!(data, key, value)
    if haskey(data, key)
        data[key] == value || error(
            "sbimpl: data key `$key` is already taken by another value")
    else
        data[key] = value
        _sb_record_static!(data, key)
    end
    key
end

_sb_level_correlation_factor!(data, lc::_BRMLevelCorrelation) =
    _sb_level_correlation_factor!(data, lc, Val(lc.kind))
_sb_level_correlation_factor!(_data, lc, ::Val{:parameter}) = lc.name
function _sb_level_correlation_factor!(data, lc, ::Val{:data})
    key = Symbol(:L_levelcor_, lc.name)
    if haskey(data, key)
        data[key] == lc.factor || error(
            "sbimpl: data key `$key` is already taken by another value")
    else
        data[key] = lc.factor
        _sb_record_static!(data, key)
    end
    key
end


# `binding ~ model(; kwargs...)` for a block with `n_terms` margins.
_sb_ranef_statement(binding, model, kwargs, n_terms::Integer) =
    Expr(:call, :~, binding, Expr(:call, _sb_ranef_model(model, n_terms),
        Expr(:parameters, _sb_ranef_kwargs(kwargs, n_terms)...)))

# Record the family of a one-margin block emitted by name: it calls the
# family's single-margin `SlicModel`, so its declaration cannot name it. An
# existing record keeps its other fields.
function _sb_record_single_margin!(data, binding, logical, family::Symbol, n_terms::Integer)
    n_terms == 1 || return nothing
    bindings = get(data, _SB_BINDINGS_KEY, nothing)
    isnothing(bindings) && return nothing
    bindings[binding] = haskey(bindings, binding) ?
        merge(bindings[binding], (; family)) : (; role=:random_effect, logical, family)
    nothing
end


# A Student-t `|ID|` block that holds a known scale or correlation has only the
# non-centered emission (its mixing weights scale the standardized draws): the
# centered Student-t families derive from the sampled-scale Gaussian ones only
# (`ranef_correlated_draws_centered*_student_t`).
_sb_refuse_centered_student_t(gname, centered_groups, id_sym) =
    gname in centered_groups && error(
        "sbimpl: group `$gname` is in `centered_groups`, but its `|$id_sym|` " *
        "block is Student-t and holds a known scale or correlation; the " *
        "centered emission of a known-value Student-t block is not " *
        "implemented. Use the default non-centered emission for this group")


# The sampled scale vector of a known-value block, from its binding and the
# record's `known_scales` (`nothing` at a sampled margin): `<binding>_tau`,
# `<binding>_tau_free` when some scale is known, or `nothing` when every scale
# is known (`<binding>_tau` is then data).
function _sb_known_scale_carrier(binding, known_scales)
    free = count(isnothing, known_scales)
    free == 0 && return nothing
    Symbol(binding, free < length(known_scales) ? :_tau_free : :_tau)
end

# The `tau` value a known-value block passes in (see `_sb_emit_known_id_bucket!`).
function _sb_emit_known_ranef_tau!(stmts, data, bucket_name, n_terms_name, priors;
                                   mod::Module)
    known = findall(_brm_is_known_scale, priors)
    free = [i for i in eachindex(priors) if !(i in known)]
    tau_name = Symbol(bucket_name, :_tau)
    # Known values are fitted-model constants: `reprocess` replays them frozen.
    if isempty(free)
        data[tau_name] = Float64[prior.value for prior in priors]
        _sb_record_static!(data, tau_name)
        return tau_name
    end
    # An unaddressed margin keeps the shared block's half-standard-Normal scale.
    free_priors = Any[isnothing(prior) ? ExprColumn(Normal) : prior
                      for prior in priors[free]]
    free_name = _sb_known_scale_carrier(bucket_name,
        Tuple(i in known ? priors[i].value : nothing for i in eachindex(priors)))
    statement = _sb_vector_prior_statement(free_name, free_name,
        free_priors, length(free); positive=true, mod, scope=mod).statement
    push!(stmts, statement)
    isempty(known) && return tau_name
    known_name = Symbol(bucket_name, :_tau_known)
    free_idx_name = Symbol(bucket_name, :_tau_free_idx)
    known_idx_name = Symbol(bucket_name, :_tau_known_idx)
    data[known_name] = Float64[priors[i].value for i in known]
    data[free_idx_name] = free
    data[known_idx_name] = known
    foreach(key -> _sb_record_static!(data, key), (known_name, free_idx_name, known_idx_name))
    push!(stmts, :($tau_name = brm_scatter_margins($free_name, $known_name,
        $free_idx_name, $known_idx_name, $n_terms_name)))
    tau_name
end

_sb_id_bucket_suffix(id_sym, g::NamedColumn) = Symbol(id_sym, :_, name(g))
_sb_id_bucket_suffix(id_sym, g::Tuple{NamedColumn,NamedColumn}) =
    Symbol(id_sym, :_, name(g[1]), :__by__, name(g[2]))
_sb_id_bucket_suffix(id_sym, g::MultiMembershipTerm) =
    Symbol(id_sym, :_, _brm_mm_suffix(g))

# Emit the shared `b_<suffix> ~ …_draws(...)` statement for one ID bucket.
# Plain group -> `ranef_correlated_draws` (or its `_cv` / `_centered` variant
# when the group is opted in); `gr(g, by=b)` group -> stratified
# `ranef_correlated_by_draws` (`ranef_correlated_by_draws_generic` when
# `sd(...)` / `cor(...)` configure it), with cv support and centered still
# rejected. Returns the idx_name callers use to slice the draw matrix per
# sub-formula.
# `group_data` is the `(idx_name, n_name)` a joined block's caller already coded
# (`_sb_ensure_joint_group_data!`); by default the block codes `g` itself.
# `cv_size` is a cv block's size expression, by default `maximum(<idx_name>)`
# (a joined block's is the largest index of any of its columns).
function _sb_emit_id_bucket_sampling!(stmts, data, bucket_name, n_terms_name, g::NamedColumn;
                                      cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                      id_sym=nothing, ranef_effect=nothing, r2d2_tau=nothing,
                                      mod::Module=@__MODULE__, r2d2_lkj_eta=1.0,
                                      group_data=_sb_ensure_group_data!(data, g),
                                      cv_size=nothing)
    idx_name, n_name = group_data
    cv_size = something(cv_size, :(maximum($idx_name)))
    gname = name(g)
    K = data[n_terms_name]
    dist = isnothing(ranef_effect) ? nothing : ranef_effect.dist
    if _brm_ranef_has_known(ranef_effect)
        isnothing(r2d2_tau) || error(
            "sbimpl: `|$id_sym|` holds a known correlation and also carries an " *
            "`r2d2` decomposition; a derived-scale block with a known " *
            "correlation is not implemented")
        _sb_emit_known_id_bucket!(stmts, data, bucket_name, n_terms_name,
                                  gname, idx_name, n_name; cv_groups,
                                  centered_groups, id_sym, ranef_effect, mod, cv_size)
        return idx_name
    end
    if !isnothing(dist)
        isnothing(r2d2_tau) || error(
            "sbimpl: `|$id_sym|` is Student-t and also carries an `r2d2` " *
            "decomposition; a derived scale for a Student-t block is not " *
            "implemented")
        _sb_emit_student_t_id_bucket!(stmts, data, bucket_name, n_terms_name,
                                      gname, idx_name, n_name, dist;
                                      cv_groups, centered_groups, id_sym,
                                      ranef_effect, mod, cv_size)
        return idx_name
    end
    if !isnothing(r2d2_tau)
        # R2D2 bucket: the marginal scales are a transformed parameter, so the
        # block goes to the derived-`tau` sibling. Centered and cv variants are
        # deliberately not wired -- a derived scale interacts with both, and
        # neither has been designed, so they fail loudly rather than silently
        # sampling something else.
        gname in centered_groups && error(
            "sbimpl: group `$gname` is in `centered_groups` and also carries an " *
            "`r2d2` decomposition; the centered path for derived marginal " *
            "scales is not implemented")
        n_groups = n_name
        if gname in cv_groups
            # Match the ordinary non-centred CV path: taint the block through
            # its size expression so only `z_flat` moves to generated
            # quantities. R², phi, the reference scales and L stay fitted and
            # remain name-transportable.
            n_cv_name = Symbol(bucket_name, :_n_g)
            push!(stmts, :($n_cv_name = $cv_size))
            n_groups = n_cv_name
        end
        tau_name = Symbol(bucket_name, :_r2d2_tau)
        push!(stmts, :($tau_name = $r2d2_tau))
        push!(stmts, _sb_ranef_statement(bucket_name, :ranef_correlated_draws_r2d2,
            Any[Expr(:kw, :group_idx, idx_name), Expr(:kw, :n_groups, n_groups),
                Expr(:kw, :n_terms, n_terms_name), Expr(:kw, :tau, tau_name),
                Expr(:kw, :lkj_eta, _sb_lkj_eta_input!(data, bucket_name, r2d2_lkj_eta, K))], K))
        _sb_record_single_margin!(data, bucket_name, gname, :ranef_correlated_draws_r2d2, K)
        return idx_name
    end
    # An explicit `ranef(:, ID) ~ Normal()` resolves an entry with no SD or
    # correlation statement; it is the default law and keeps the default
    # emission byte for byte.
    if !isnothing(ranef_effect) && !(ranef_effect.has_sd || ranef_effect.has_cor)
        ranef_effect = nothing
    end
    lkj_eta = isnothing(ranef_effect) ? nothing : ranef_effect.lkj_eta
    generic_prior = !isnothing(ranef_effect)
    generic_config = generic_prior ?
        _sb_generic_ranef_submodel(ranef_effect.sd_prior,
                                   gname in centered_groups; mod) : nothing
    generic_model = generic_prior ? generic_config.model : nothing
    generic_dependency_kwargs = generic_prior ?
        [Expr(:kw, k, v) for (k, v) in generic_config.inputs] : Any[]
    if generic_prior
        family = gname in centered_groups ? :ranef_correlated_draws_centered_generic :
                                          :ranef_correlated_draws_generic
        _sb_record_binding!(data, bucket_name, :random_effect, gname; family)
    end
    n_groups = n_name
    if gname in cv_groups
        # Same submodel as the default branch; only the SIZE EXPRESSION differs.
        # Tracing `maximum(<g>_idx)` at the CALL SITE carries the cv taint on
        # `<g>_idx` into the submodel's declared size, so a `maybecv(:<g>_idx)`
        # mark flips the whole block to a generated-quantities re-draw. Value and
        # column-major layout are unchanged. Bound to a named local first so the
        # size appears once as `int <b>_n_g = max(<g>_idx);` instead of being
        # inlined into every declaration.
        n_groups = Symbol(bucket_name, :_n_g)
        push!(stmts, :($n_groups = $cv_size))
    end
    kwargs = Any[Expr(:kw, :group_idx, idx_name), Expr(:kw, :n_groups, n_groups),
                 Expr(:kw, :n_terms, n_terms_name)]
    if isnothing(ranef_effect)
        # The cv size expression keeps the non-centered default (`SBBRMI`
        # refuses a group in both `cv_groups` and `centered_groups`).
        family = gname in centered_groups && !(gname in cv_groups) ?
            :ranef_correlated_draws_centered : :ranef_correlated_draws
        push!(stmts, _sb_ranef_statement(bucket_name, family, kwargs, K))
        _sb_record_single_margin!(data, bucket_name, gname, family, K)
    else
        push!(stmts, _sb_ranef_statement(bucket_name, generic_model,
            Any[kwargs..., Expr(:kw, :lkj_eta, _sb_lkj_eta_input!(data, bucket_name, lkj_eta, K)),
                generic_dependency_kwargs...], K))
    end
    idx_name
end
function _sb_emit_id_bucket_sampling!(stmts, data, bucket_name, n_terms_name,
                                       g::Tuple{NamedColumn,NamedColumn};
                                       cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                       id_sym=nothing, ranef_effect=nothing, r2d2_tau=nothing,
                                       mod::Module=@__MODULE__, r2d2_lkj_eta=1.0)
    gname, bname = name(g[1]), name(g[2])
    id_str = isnothing(id_sym) ? "ID" : String(id_sym)
    isnothing(r2d2_tau) || error(
        "sbimpl: `r2d2` decompositions for stratified `|$id_str| " *
        "gr($gname, by=$bname)` buckets are not yet supported")
    _brm_ranef_has_known(ranef_effect) && error(
        "sbimpl: known scales or correlations (`sd(...) = value`, " *
        "`cor(...) = R`) for stratified `|$id_str| gr($gname, by=$bname)` " *
        "buckets are not yet supported")
    isnothing(ranef_effect) || isnothing(ranef_effect.dist) || error(
        "sbimpl: Student-t random-effect laws for stratified `|$id_str| " *
        "gr($gname, by=$bname)` buckets are not yet supported")
    gname in centered_groups && error(
        "sbimpl: centered parameterization requested for group `$gname`, but it ",
        "appears in a `(… |$id_str| gr($gname, by=$bname))` stratified ID bucket ",
        "(one Cholesky per stratum). The centered variants emit a plate over a ",
        "single shared covariance and have no per-stratum form -- not yet ",
        "supported. Use a plain `(… |$id_str| $gname)` bucket, or leave ",
        "`$gname` non-centered.")
    info = _sb_ensure_group_data!(data, g)
    n_groups_name = info.n_name
    if gname in cv_groups
        # The group plate's outer size is the cv-tainted surface. The stratum
        # L/tau plates remain fitted under a `maybecv(<g>_idx)` mark.
        n_cv_name = Symbol(bucket_name, :_n_g)
        push!(stmts, :($n_cv_name = maximum($(info.idx_name))))
        n_groups_name = n_cv_name
    end
    K = data[n_terms_name]
    kwargs = Any[Expr(:kw, :group_idx, info.idx_name), Expr(:kw, :n_groups, n_groups_name),
                 Expr(:kw, :n_terms, n_terms_name), Expr(:kw, :stratum_idx, info.s_idx_name),
                 Expr(:kw, :n_strata, info.n_strata_name)]
    # An explicit `ranef(:, ID) ~ Normal()` with no SD or correlation statement
    # is the default law and keeps the default emission byte for byte.
    if isnothing(ranef_effect) || !(ranef_effect.has_sd || ranef_effect.has_cor)
        push!(stmts, _sb_ranef_statement(bucket_name, :ranef_correlated_by_draws, kwargs, K))
        _sb_record_single_margin!(data, bucket_name, gname, :ranef_correlated_by_draws, K)
    else
        config = _sb_stratified_ranef_submodel(ranef_effect.sd_prior; mod)
        _sb_record_binding!(data, bucket_name, :random_effect, gname;
                            family=:ranef_correlated_by_draws_generic)
        push!(stmts, _sb_ranef_statement(bucket_name, config.model,
            Any[kwargs..., Expr(:kw, :lkj_eta,
                    _sb_lkj_eta_input!(data, bucket_name, ranef_effect.lkj_eta, K)),
                (Expr(:kw, k, v) for (k, v) in config.inputs)...], K))
    end
    info.idx_name
end

# `(… | ID | mm(...))`: one shared draws block over the call's joint member
# levels, which every predictor naming the ID reads as a weighted sum over its
# rows' members (`_sb_emit_id_mm_ranef_block!`). Its `sd(...)`/`cor(...)`
# statements take the sampled-scale family an ordinary `|ID|` block takes.
# Returns the call's data keys (`_sb_ensure_group_data!`).
function _sb_emit_id_bucket_sampling!(stmts, data, bucket_name, n_terms_name,
                                       g::MultiMembershipTerm;
                                       cv_groups=Set{Symbol}(), centered_groups=Set{Symbol}(),
                                       id_sym=nothing, ranef_effect=nothing, r2d2_tau=nothing,
                                       mod::Module=@__MODULE__, r2d2_lkj_eta=1.0)
    block = "the multi-membership `|$id_sym|` block $(_sb_group_label(g))"
    isnothing(r2d2_tau) || error(
        "sbimpl: `r2d2` decompositions over $block are not yet supported")
    _brm_ranef_has_known(ranef_effect) && error(
        "sbimpl: known scales or correlations (`sd(...) = value`, ",
        "`cor(...) = R`) for $block are not yet supported")
    isnothing(ranef_effect) || isnothing(ranef_effect.dist) || error(
        "sbimpl: Student-t random-effect laws for $block are not yet supported")
    members = _brm_mm_group_names(g)
    cv_hit = intersect(Set(members), cv_groups)
    isempty(cv_hit) || error(
        "sbimpl: cv-contagious sizing for `mm(...)` is not yet supported ",
        "(requested membership columns: $(collect(cv_hit)))")
    centered_hit = intersect(Set(members), centered_groups)
    isempty(centered_hit) || error(
        "sbimpl: centered parameterization for `mm(...)` is not supported ",
        "(requested membership columns: $(collect(centered_hit))); leave ",
        "$block non-centered")
    info = _sb_ensure_group_data!(data, g)
    K = data[n_terms_name]
    kwargs = Any[Expr(:kw, :group_idx, info.idx_name), Expr(:kw, :n_groups, info.n_name),
                 Expr(:kw, :n_terms, n_terms_name)]
    # An explicit `ranef(:, ID) ~ Normal()` with no SD or correlation statement
    # is the default law and keeps the default emission byte for byte.
    family = if isnothing(ranef_effect) || !(ranef_effect.has_sd || ranef_effect.has_cor)
        push!(stmts, _sb_ranef_statement(bucket_name, :ranef_correlated_draws, kwargs, K))
        K == 1 ? :ranef_correlated_draws : nothing
    else
        config = _sb_generic_ranef_submodel(ranef_effect.sd_prior, false; mod)
        push!(stmts, _sb_ranef_statement(bucket_name, config.model,
            Any[kwargs..., Expr(:kw, :lkj_eta,
                    _sb_lkj_eta_input!(data, bucket_name, ranef_effect.lkj_eta, K)),
                (Expr(:kw, k, v) for (k, v) in config.inputs)...], K))
        :ranef_correlated_draws_generic
    end
    # The ID marks this block for `_ranef_blocks`, whose ID-less `mm(...)`
    # blocks are `b_<predictor>_<suffix>`, and for `_sb_mm_name_taken`.
    _sb_record_binding!(data, bucket_name, :random_effect, info.suffix;
                        family, id=id_sym)
    info
end

# A ranef grouping column reaches Stan only through its dense integer index
# (`<g>_idx` / `n_<g>`), so the raw labels the generic data prepass wrote under
# `g` are normally dead data — and may be strings, which are not Stan data at
# all. The FIRST visit removes `data[g]`, so every later emitter sees exactly
# the data it always saw; re-entries (this helper backs every emitter that needs
# the index) leave `data[g]` alone. The removed value is kept, because `data` is
# shared with `_sb_submodel_rhs!` hooks: a hook may store and read its own
# `data[g]`, before or after this pass. `_sb_settle_group_columns!` restores it
# once emission is complete if a statement reads `g`.
function _sb_note_group_column!(data, colname::Symbol)
    noted = data[_SB_GROUP_COLUMNS_KEY]
    haskey(noted, colname) && return nothing
    noted[colname] = haskey(data, colname) ? Some(pop!(data, colname)) : nothing
    nothing
end

# BRM owns the index names it derives from a grouping column (`<g>_idx`,
# `n_<g>`, the `gr(g, by=b)` `__by__` names). Re-entry stores the same value. A
# DIFFERENT value already stored there was written by someone else (a
# `_sb_submodel_rhs!` hook), and overwriting it would silently change what that
# writer's statement reads.
function _sb_set_group_index_datum!(data, key::Symbol, value, gname::Symbol)
    joint = _sb_joint_group_record(data, key)
    haskey(data, key) && !isequal(data[key], value) && !isnothing(joint) && error(
        "sbimpl: `$gname` groups a shared `|ID|` block whose predictors join the ",
        "columns $(join(("`$c`" for c in joint.columns), ", ")) by label, so `$key` ",
        "codes `$gname` into their $(length(joint.levels)) joint levels. Another ",
        "random-effect block groups by `$gname` alone, over its own levels, and ",
        "would read a different coding under the same name. Give that block the ",
        "same `|ID|`, or group it by a copy of the column under another name.")
    haskey(data, key) && !isequal(data[key], value) && error(
        "sbimpl: `$key` is the index BRM derives from the ranef grouping column ",
        "`$gname`, but `data[:$key]` already holds a different value written by ",
        "another term (e.g. a `_sb_submodel_rhs!` hook). Overwriting it would ",
        "change what that term's statement reads. Store that term's data under a ",
        "name BRM does not derive — the raw column name `$gname` itself is fine.")
    data[key] = value
    nothing
end

# Symbols an emitted statement reads as values. A keyword argument's NAME is a
# label, not a read (`subjects=subjects_eff` reads only `subjects_eff`), and a
# plain `x = …` binds `x` rather than reading it. Non-expression payloads (a
# nested `@slic` model, a function) are opaque: data reaches them only through
# the call arguments walked here.
_sb_read_symbols!(out, _) = out
_sb_read_symbols!(out, x::Symbol) = push!(out, x)
function _sb_read_symbols!(out, x::Expr)
    args = x.head === :kw ? x.args[2:end] :
           x.head === :(=) && x.args[1] isa Symbol ? x.args[2:end] : x.args
    foreach(a -> _sb_read_symbols!(out, a), args)
    out
end

# Settle the raw grouping columns noted by `_sb_note_group_column!` against the
# finished statements. A column no statement reads stays out of the Stan data,
# as it always did (a hook value written after the first visit and never read
# is dropped too). A column a statement reads is that statement's data: keep
# what is stored now, or restore the value the first visit removed. If that
# value cannot be Stan data (raw string labels), the generic non-Stan drop
# would delete it silently and the build would die later in StanBlocks naming
# neither BRM nor the statement, so refuse here.
function _sb_settle_group_columns!(stmts, data, noted)
    reads = Set{Symbol}()
    foreach(st -> _sb_read_symbols!(reads, st), stmts)
    for (g, removed) in noted
        g in reads || (delete!(data, g); continue)
        haskey(data, g) || isnothing(removed) || (data[g] = something(removed))
        haskey(data, g) || continue
        _sb_is_stan_data_value(data[g]) && continue
        reader = stmts[findfirst(st -> g in _sb_read_symbols!(Set{Symbol}(), st), stmts)]
        error(
            "sbimpl: the emitted statement `$reader` reads `$g`, which is also a ",
            "ranef grouping column, but `data[:$g]` holds $(eltype(data[g])) ",
            "labels, which are not valid Stan data. Store an integer coding under ",
            "`$g` in the term that reads it, or read BRM's dense index `$(g)_idx` ",
            "(levels `1:n_$g`) instead.")
    end
    nothing
end

# The `:group_index` record of `key` when a joined `|ID|` block wrote it, else
# `nothing`.
function _sb_joint_group_record(data, key::Symbol)
    pp = get(data, _SB_PREPROC_KEY, nothing)
    pp isa _SBPreprocContext && (pp = pp.recorded)
    entry = pp isa AbstractDict ? get(pp, key, nothing) : nothing
    entry isa PreprocEntry && entry.kind === :group_index &&
        haskey(entry.const_, :columns) ? entry.const_ : nothing
end

# The group data of an `|ID|` bucket whose predictors group their rows by
# different columns: one level set for the block (`_brm_joint_levels`; on a
# frozen replay the fitted one), sized by `n_<first column>`, and each column's
# rows coded into it as `<column>_idx`. Every column's `:group_index` record
# carries the joint levels and the columns they join, so a replay codes it into
# the fitted levels and a refit (`freeze_constants=false`) re-joins the new
# columns. Returns the per-column index names and the size name.
#
# `redraw` (`_sb_joint_redraw_spec`) names columns whose labels are redrawn:
# each of those is coded into the labels they name together instead, and its
# record keeps the block's joint levels and the redraw's data keys, which every
# replay rewrites from its own labels (`_sb_joint_redraw_data`).
function _sb_ensure_joint_group_data!(data, columns::Vector{NamedColumn}, id_sym::Symbol;
                                      redraw=nothing)
    raws = map(columns) do g
        g_backing = _as_data_column(parent(g))
        isnothing(g_backing) && error("sbimpl: group `$(name(g))` must be a raw data column")
        name(g) => parent(g_backing)
    end
    names = Tuple(first.(raws))
    n_name = Symbol(:n_, first(names))
    frozen = _sb_frozen_preproc(data)
    fitted = isnothing(frozen) ? nothing : get(frozen, Symbol(first(names), :_idx), nothing)
    levels = fitted isa PreprocEntry && fitted.kind === :group_index ?
        _sb_joint_fitted_levels(fitted) : _brm_joint_levels(raws; id=id_sym, prefix="sbimpl")
    _sb_set_group_index_datum!(data, n_name, length(levels), first(names))
    redrawn = isnothing(redraw) ? () : redraw.columns
    record = isnothing(redraw) ? nothing : (; columns=redrawn, joint_levels=levels,
        redraw.keys, redraw.order, redraw.n_kept)
    new_levels = isnothing(redraw) ? nothing :
        _brm_label_union([c => raw for (c, raw) in raws if c in redrawn];
                         id=id_sym, prefix="sbimpl")
    idx_names = Dict{Symbol,Symbol}()
    for (gname, raw) in raws
        idx_name = idx_names[gname] = Symbol(gname, :_idx)
        _sb_note_group_column!(data, gname)
        const_ = gname in redrawn ?
            (; levels=new_levels, n_groups_key=redraw.keys.n, columns=names, id=id_sym,
               redraw=record) :
            (; levels, n_groups_key=n_name, columns=names, id=id_sym)
        _sb_set_group_index_datum!(data, idx_name,
            _sb_apply_group_levels(const_.levels, raw, gname), gname)
        _sb_record_preproc!(data, idx_name, PreprocEntry(:group_index, const_, gname, true))
    end
    isnothing(redraw) || for (key, value) in _sb_joint_redraw_data(record, new_levels)
        data[key] = value
    end
    idx_names, n_name
end

# A joined block's fitted joint levels, from any of its columns' records.
_sb_joint_fitted_levels(e::PreprocEntry) =
    haskey(e.const_, :redraw) ? e.const_.redraw.joint_levels : e.const_.levels

# The data a joined block's redraw reads for redrawn `levels`: their count, each
# one's position among the fitted joint levels (0 for a label the fit did not
# see), and the margin order with its count of kept margins.
_sb_joint_redraw_data(redraw, levels) = Dict{Symbol,Any}(
    redraw.keys.n => length(levels),
    redraw.keys.pos => Int[something(findfirst(isequal(l), redraw.joint_levels), 0)
                           for l in levels],
    redraw.keys.order => redraw.order,
    redraw.keys.n_kept => redraw.n_kept)

# The labels a replay's redrawn columns of a joined block name together.
_sb_joint_redraw_levels(redraw, id, df) = _brm_label_union(
    [c => _brm_df_column(df, c) for c in redraw.columns]; id, prefix="sbimpl: reprocess")

# Ensure `group_idx` / `n_groups` for a plain-group ranef descriptor are stashed
# in `data`. Idempotent — safe to call from both the ID pre-pass and the per-
# target plain-block emitter. Returns the (idx_name, n_name) pair used in stmts.
function _sb_ensure_group_data!(data, g::NamedColumn)
    g_backing = _as_data_column(parent(g))
    isnothing(g_backing) && error("sbimpl: group `$(name(g))` must be a raw data column")
    gname = name(g)
    idx_name = Symbol(gname, :_idx)
    n_name   = Symbol(:n_, gname)
    n_levels, g_idx = _brm_level_index(parent(g_backing))
    _sb_note_group_column!(data, gname)
    _sb_set_group_index_datum!(data, idx_name, g_idx, gname)
    _sb_set_group_index_datum!(data, n_name, n_levels, gname)
    _sb_record_group_index!(data, idx_name, n_name, gname, parent(g_backing))
    idx_name, n_name
end

# Stratified variant for `gr(g, by=b)`: stashes g_idx / n_groups as well as
# stratum_idx / n_strata under block-local names (suffixed with `__by__`) so
# this block never clashes with a plain `(... | g)` bucket on the same group.
function _sb_ensure_group_data!(data, g::Tuple{NamedColumn,NamedColumn})
    gcol, bcol = g
    g_backing = _as_data_column(parent(gcol))
    b_backing = _as_data_column(parent(bcol))
    isnothing(g_backing) && error("sbimpl: group `$(name(gcol))` must be a raw data column")
    isnothing(b_backing) && error("sbimpl: `by=$(name(bcol))` must be a raw data column")
    gname, bname = name(gcol), name(bcol)
    n_groups, g_idx = _brm_level_index(parent(g_backing))
    n_strata, b_idx = _brm_level_index(parent(b_backing))
    _sb_note_group_column!(data, gname)
    _sb_note_group_column!(data, bname)
    stratum_idx = _sb_stratum_idx(g_idx, b_idx, gname, bname)
    suffix = Symbol(gname, :__by__, bname)
    idx_name       = Symbol(suffix, :_idx)
    n_name         = Symbol(:n_, suffix)
    s_idx_name     = Symbol(suffix, :_stratum_idx)
    n_strata_name  = Symbol(:n_strata_, suffix)
    _sb_set_group_index_datum!(data, idx_name, g_idx, gname)
    _sb_set_group_index_datum!(data, n_name, n_groups, gname)
    _sb_set_group_index_datum!(data, s_idx_name, stratum_idx, gname)
    _sb_set_group_index_datum!(data, n_strata_name, n_strata, gname)
    keys = (; idx_name, n_name, s_idx_name, n_strata_name)
    _sb_record_group_index!(data, keys, gname, bname, parent(g_backing),
                            parent(b_backing), stratum_idx)
    keys
end

# Emit the per-sub-formula reference to a pre-emitted ID bucket: slice the
# bucket's draw matrix at this target's column range, apply this target's Z,
# and append the resulting per-row contribution to `summands`.
function _sb_emit_id_ranef_block!(stmts, data, target::Symbol, info, gterms, summands;
                                  term_overrides=Dict{Symbol,Any}())
    (; bucket_name, cols, idx_name, suffix) = info
    r_name = Symbol(:r_, target, :_, suffix)
    if length(gterms) == 1 && only(gterms) isa _SBCellMeansTerm
        term = only(gterms).term
        codes = _sb_cat_levels(term)
        if codes isa _BRMMemberCodes
            margin = name(term)
            data[margin] = codes.rows
            positions = Symbol(:col_idx_, target, :_, suffix)
            data[positions] = collect(Int, cols)
            _sb_record_static!(data, positions)
            push!(stmts, :($r_name = brm_member_effects($bucket_name, $idx_name, $margin, $positions)))
            push!(summands, r_name)
            return
        end
    end
    col_exprs = Any[]
    for t in gterms
        _sb_ranef_cols!(col_exprs, data, stmts, t, gterms;
                        group_idx=idx_name, term_overrides, target)
    end
    length(col_exprs) == length(cols) ||
        error("sbimpl: id-bucket `$suffix` for target `$target`: expanded $(length(col_exprs)) columns but reserved $(length(cols)) — internal mismatch")
    if length(cols) == 1
        col_idx = first(cols)
        if suffix in get(data, :__brm_collection_buckets__, ())
            index = Symbol(:col_idx_, target, :_, suffix)
            data[index] = col_idx
            _sb_record_static!(data, index)
            col_idx = index
        end
        if length(gterms) == 1 && gterms[1] === 1
            # Intercept fast path: Z is all-ones, skip the elementwise multiply.
            push!(stmts, :($r_name = $bucket_name[$idx_name, $col_idx]))
        else
            push!(stmts, :($r_name = $(col_exprs[1]) .* $bucket_name[$idx_name, $col_idx]))
        end
    else
        Z_name       = Symbol(:Z_, target, :_, suffix)
        col_idx_name = Symbol(:col_idx_, target, :_, suffix)
        data[col_idx_name] = collect(Int, cols)
        _sb_record_static!(data, col_idx_name)
        push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
        push!(stmts, :($r_name = rows_dot_product($Z_name, $bucket_name[$idx_name, $col_idx_name])))
    end
    push!(summands, r_name)
end

# One predictor's slice of an `|ID|` `mm(...)` block: each row sums its
# members' effects at this predictor's columns, weighted as the call states, as
# the ID-less block's `multi_membership_*` gather does.
function _sb_emit_id_mm_ranef_block!(stmts, data, target::Symbol, info, gterms, summands;
                                     term_overrides=Dict{Symbol,Any}())
    (; bucket_name, cols, suffix, mm) = info
    r_name = Symbol(:r_, target, :_, suffix)
    rows = (mm.idx_name, mm.weight_name, mm.n_obs_name, mm.n_memberships_name)
    if length(cols) == 1 && length(gterms) == 1 && only(gterms) === 1
        push!(stmts, :($r_name = multi_membership_intercept(
            $bucket_name[:, $(only(cols))], $(rows...))))
        push!(summands, r_name)
        return
    end
    col_exprs = Any[]
    for t in gterms
        _sb_ranef_cols!(col_exprs, data, stmts, t, gterms; term_overrides, target)
    end
    length(col_exprs) == length(cols) ||
        error("sbimpl: id-bucket `$suffix` for target `$target`: expanded $(length(col_exprs)) columns but reserved $(length(cols)) — internal mismatch")
    Z_name = Symbol(:Z_, target, :_, suffix)
    col_idx_name = Symbol(:col_idx_, target, :_, suffix)
    data[col_idx_name] = collect(Int, cols)
    _sb_record_static!(data, col_idx_name)
    push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
    push!(stmts, :($r_name = multi_membership_correlated(
        $Z_name, $bucket_name[:, $col_idx_name], $(rows...))))
    push!(summands, r_name)
end

# Several `|ID|` slices one sub-formula reads through the SAME grouping index
# add up as ONE product per row. Each term of an addressed `(… || g)` is its own
# one-margin bucket, and `(1 | a | g) + (x | b | g)` reads two:
#
#     sum_b rows_dot_product(Z_b, B_b[idx, cols_b])
#       == rows_dot_product(hcat(Z_b...), hcat(B_b[:, cols_b]...)[idx, :])
#
# Emitted slice by slice, every term gathered, scaled and summed its own per-row
# vector, so the gradient's per-row work grew with the number of terms (snag
# `uncorrelated-gro-ce63c15a`: 42 `||` terms over 43,796 rows). Here the
# per-level effects (`n_groups x K`, small) are put side by side and gathered
# once. The buckets, their coordinates and their descriptor outputs are those of
# the separate slices; only the order of the per-row sum changes.
function _sb_emit_id_ranef_slices!(stmts, data, target::Symbol, slices, summands;
                                   term_overrides=Dict{Symbol,Any}())
    if haskey(first(first(slices)), :mm)
        for (info, gterms) in slices
            _sb_emit_id_mm_ranef_block!(stmts, data, target, info, gterms, summands;
                                        term_overrides)
        end
        return
    end
    if length(slices) == 1
        info, gterms = only(slices)
        return _sb_emit_id_ranef_block!(stmts, data, target, info, gterms, summands;
                                        term_overrides)
    end
    idx_name = first(slices)[1].idx_name
    col_exprs = Any[]
    effects = Any[]
    for (info, gterms) in slices
        (; bucket_name, cols, suffix) = info
        n_before = length(col_exprs)
        for t in gterms
            _sb_ranef_cols!(col_exprs, data, stmts, t, gterms;
                            group_idx=idx_name, term_overrides, target)
        end
        length(col_exprs) - n_before == length(cols) ||
            error("sbimpl: id-bucket `$suffix` for target `$target`: expanded $(length(col_exprs) - n_before) columns but reserved $(length(cols)) — internal mismatch")
        append!(effects, (:($bucket_name[:, $c]) for c in cols))
    end
    s = String(idx_name)
    stem = Symbol(endswith(s, "_idx") ? s[1:(end - 4)] : s, :__joint)
    Z_name = Symbol(:Z_, target, :_, stem)
    E_name = Symbol(:E_, target, :_, stem)
    r_name = Symbol(:r_, target, :_, stem)
    push!(stmts, :($Z_name = $(Expr(:call, :hcat, col_exprs...))))
    push!(stmts, :($E_name = $(Expr(:call, :hcat, effects...))))
    push!(stmts, :($r_name = rows_dot_product($Z_name, $E_name[$idx_name, :])))
    push!(summands, r_name)
end

# Extract pop terms from `1 + a + c1 [+ (...|g)]`. `0` is the standard
# formula-language drop-intercept marker (e.g. `loc ~ 0 + ftime`) and
# contributes no predictor column, so it's filtered out here.
_sb_terms(x) = (acc = Any[]; _sb_collect_terms!(acc, x); acc)
_sb_collect_terms!(acc, x::ExprColumn) = _sb_collect_terms_expr!(acc, getf(x), x)
_sb_collect_terms!(acc, x::Int) = x == 0 ? nothing : push!(acc, x)
_sb_collect_terms!(acc, x) = push!(acc, x)
_sb_collect_terms_expr!(acc, ::typeof(+), x) = foreach(a -> _sb_collect_terms!(acc, a), getargs(x))
# `(expr | group)` is kept as-is; `_sb_linear_predictor!` splits it off into
# the ranef side of the additive linear predictor.
_sb_collect_terms_expr!(acc, ::typeof(|), x) = push!(acc, x)
# `a * b` is a term of its own here: the product of two columns was replaced by its
# main effects and interaction when the model was built (`_brm_resolve_products`).
# What is left is a column times numbers, one materialised column (popefs supplies
# its beta), or a `*` that references a sampled coefficient. That is NOT a formula
# term and is rejected in `_sb_predictor_term!(::typeof(*))` with a pointer to the
# assignment (`=`) form, so that `coef * col` has exactly one spelling.
_sb_collect_terms_expr!(acc, ::typeof(*), x) = push!(acc, x)
# `factor(c, ref=k)`: configurable reference level for a categorical
# column. Re-encode at term-collection time (swap level k <-> the lowest code)
# and inject a synthetic NamedColumn with the recoded data, so the
# downstream categorical pipeline (treatment-coded dummies relative to
# level 1) reuses unchanged. An integer-leveled `CategoricalVector` codes its
# unwrapped values the same way; a string-leveled one or a plain string column
# goes through `_sb_string_factor_column` (level VALUES, `ref="level"`). The
# recoded column is an `_SBReleveledFactor`, which remembers the source its
# records replay from. The reference is checked against the column's level set,
# which a replay re-emission supplies from the fit (`_SBFittedLevels`).
_sb_collect_terms_expr!(acc, ::typeof(factor), x::ExprColumn) = begin
    args = getargs(x); kw = getkwargs(x)
    length(args) == 1 || error("sbimpl: `factor(...)` expects 1 positional arg, got $(length(args))")
    inner_raw = only(args)
    inner = _as_named_column(inner_raw)
    isnothing(inner) && error("sbimpl: `factor(...)` expects a NamedColumn, got $(typeof(inner_raw))")
    backing = _as_data_column(parent(inner))
    isnothing(backing) && error("sbimpl: `factor($(name(inner)))` expects a raw data column")
    data = parent(backing)
    if data isa CA.CategoricalVector && CA.leveltype(data) <: Integer
        backing = DataColumn(_sb_integer_factor_values(data))
        data = parent(backing)
    end
    _brm_is_string_categorical_data(data) &&
        return push!(acc, _sb_string_factor_column(x, inner, data))
    raw = _as_int_vec(data)
    isnothing(raw) && error("sbimpl: `factor($(name(inner)))` expects integer, string or " *
        "`CategoricalVector` data, got $(typeof(data))")
    haskey(kw, :ref) || return push!(acc, NamedColumn(name(inner), backing))
    ref = _as_integer(kw.ref)
    isnothing(ref) && error("sbimpl: `factor(...; ref=k)` expects an integer level, got $(typeof(kw.ref))")
    levels = _brm_integer_factor_levels(name(inner), parent(_as_data_column(parent(inner))))
    _brm_check_integer_reference(levels, ref, name(inner); prefix="sbimpl")
    base = _brm_integer_factor_base(levels)
    ref == base && return push!(acc, NamedColumn(name(inner), backing))
    # Report unseen replay values in the source codes, before swapping the reference.
    _brm_fit_frozen(name(inner); predictor=true) &&
        _brm_apply_fitted_levels(levels, raw; prefix="sbimpl")
    block = _brm_integer_factor_block(name(inner), ref, levels)
    push!(acc, NamedColumn(block, DataColumn(_SBReleveledFactor(
        _sb_relevel_codes(raw, ref, base), sort(_sb_relevel_codes(collect(Int, levels), ref, base)),
        _SBFactorSource(block, name(inner), Int(ref), base)))))
end
# A string `factor(...)` term as the categorical column `_sb_emit_cat!` codes:
# the backend-neutral string design's `sort(unique)` level order with the
# reference swapped into first place (`_brm_string_factor_population_columns`),
# carried with that level order so emitted labels keep the level values. Its
# name is the term's block name (`c`, or `c__ref_<level>` for a non-default
# reference), which the cell-means choice and prior addresses resolve against.
function _sb_string_factor_column(term, inner, data::AbstractVector)
    values = _brm_factor_values(data)
    any(ismissing, values) && error(
        "sbimpl: `factor($(name(inner)))` has missing values; a categorical " *
        "predictor needs a level on every row")
    fit = _brm_fitted_string_levels(name(inner), data)
    isempty(fit) && error("sbimpl: `factor($(name(inner)))` observes no level")
    ref = get(getkwargs(term), :ref, first(fit))
    levels = _sb_string_factor_levels(fit, ref, name(inner))
    block = _brm_categorical_term_block(term)
    Base.isidentifier(block) || error(
        "sbimpl: `factor($(name(inner)); ref=$(repr(ref)))` names its emitted " *
        "block `$block`, which is not a valid identifier; choose a reference " *
        "level whose value is identifier-safe")
    if block === name(inner)
        # A replay re-emission's levels are the fitted ones: report an unseen
        # replay level as every other categorical replay does.
        _brm_apply_fitted_levels(levels, values; prefix="sbimpl")
        return NamedColumn(block, DataColumn(CA.categorical(values; levels)))
    end
    NamedColumn(block, DataColumn(_SBReleveledFactor(
        collect(values), levels, _SBFactorSource(block, name(inner), String(ref)))))
end

# `(t1 + t2 + ... || g)` zerocorr ranefs: independent variances per term,
# no shared correlation. Expand into N separate `(t_i | g_nocor_i)` ran
# terms with synthetic group names so the ran-term coalescer in
# `_sb_emit_ranefs!` keeps them as separate (degenerate K=1) blocks.
#
# The intercept-suppressing `0` (`0 + x || g` == "uncorrelated slope x, no
# intercept") is the standard formula-language drop-intercept marker and
# contributes no term -- drop it BEFORE splitting into per-term nocor groups,
# exactly as `_sb_collect_terms!(::Int)` does on the correlated `|` path. Left
# in, `0` claimed its own `g__nocor__1` group that then had zero terms after
# `_sb_terms` dropped it in `_sb_emit_ranefs!`, so `(0 + x || g)` -- a single
# uncorrelated slope, and a documented feature-atlas example -- errored on "no
# terms" instead of emitting that lone slope as an independent scalar ranef.
_sb_collect_terms_expr!(acc, ::typeof(doublepipe), x) = begin
    args = getargs(x)
    length(args) == 2 || error("sbimpl: `||` zerocorr expects 2 args, got $(length(args))")
    lhs, rhs = args
    rhs_nc = _as_named_column(rhs)
    isnothing(rhs_nc) && error("sbimpl: `||` zerocorr RHS must be a NamedColumn group, got $(typeof(rhs))")
    for (i, term) in enumerate(_sb_zerocorr_terms(lhs, name(rhs_nc)))
        nocor = NamedColumn(Symbol(name(rhs_nc), :__nocor__, i), parent(rhs_nc))
        push!(acc, ExprColumn(|, term, nocor))
    end
end

# The single-term blocks `(t1 + t2 + ... || g)` stands for, in order: the raw
# effect each independent block declares. Each term becomes its OWN block,
# which on its own has no intercept. The per-level decision belongs to the
# ORIGINAL left-hand side, so every categorical term that is not the one it
# selects is pinned to treatment coding here, with the same switch a user
# would write, and a product keeps the coding it has there.
function _sb_zerocorr_terms(lhs, gname::Symbol)
    inner = filter(!_sb_is_drop_intercept, _zerocorr_inner(lhs))
    isempty(inner) && error(
        "sbimpl: `(… || $gname)` has no terms after dropping `0`; an ",
        "uncorrelated block needs at least one slope or intercept term")
    cellmeans_block = _brm_cellmeans_block(inner)
    terms = Any[]
    for term in inner
        if !isnothing(_brm_categorical_term_block(term))
            if !isnothing(cellmeans_block) &&
               _brm_categorical_term_block(term) === cellmeans_block &&
               !_brm_requests_treatment_coding(term)
                cellmeans_block = nothing
            else
                term = _sb_treatment_coded(term)
            end
        end
        push!(terms, _brm_settled_product(term))
    end
    terms
end

_sb_treatment_coded(term::NamedColumn) = ExprColumn(factor, term; cmc=false)
_sb_treatment_coded(term::ExprColumn{typeof(factor)}) =
    ExprColumn(factor, getargs(term)...; getkwargs(term)..., cmc=false)

# The `0` drop-intercept marker (`x::Int == 0`), matching `_sb_collect_terms!`.
_sb_is_drop_intercept(t) = t isa Int && t == 0
_zerocorr_inner(lhs::ExprColumn) = getf(lhs) === (+) ? collect(getargs(lhs)) : Any[lhs]
_zerocorr_inner(lhs) = Any[lhs]
# `a & b` is the interaction operator (parallels StatsModels.jl). `&` has
# higher precedence than `+` in Julia, so `1 + a + b + a&b` naturally parses
# as `+(1, a, b, a&b)` and the normal `+`-flatten path applies. We deliberately
# chose `&` over R's `:` because Julia parses `:` as lower-precedence than
# `+`, which forces a precedence-peel hack that breaks chained interactions.
_sb_collect_terms_expr!(acc, _, x) = push!(acc, x)

# Pop-term column accumulator. Most terms produce a single column via
# `_sb_predictor_col`; interactions (`a:b`) can produce multiple columns
# depending on operand types, so we push into a caller-owned vector.
# `pop_terms` is threaded so the intercept emitter can borrow N from a
# data-backed peer in the same formula (deterministic) rather than
# probing the shared `data` dict in hash order.
# A predictor term may legitimately contribute NO column: a `mo(c)` over a
# single-level factor has 0 increments, so its free-beta effect is identically 0
# and it vanishes rather than emitting a `simplex[0]` (which Stan rejects). Such
# terms return `nothing`; drop them instead of pushing a `nothing` into `cols`.
_sb_maybe_push_col!(cols, ::Nothing) = cols
_sb_maybe_push_col!(cols, c) = push!(cols, c)
_sb_pop_cols!(cols, t, data, stmts, pop_terms=(); obs_n=nothing, ran_terms=(), direct_terms=(), target=nothing, group_block_lookup=Dict(), term_overrides=Dict{Symbol,Any}()) =
    _sb_maybe_push_col!(cols, _sb_predictor_col(t, data, stmts, pop_terms; obs_n, ran_terms, direct_terms, target, group_block_lookup, term_overrides))
_sb_pop_cols!(cols, t::ExprColumn, data, stmts, pop_terms=(); obs_n=nothing, ran_terms=(), direct_terms=(), target=nothing, group_block_lookup=Dict(), term_overrides=Dict{Symbol,Any}()) =
    _sb_pop_cols_expr!(cols, getf(t), t, data, stmts, pop_terms; obs_n, ran_terms, direct_terms, target, group_block_lookup, term_overrides)
_sb_pop_cols_expr!(cols, ::Any, t, data, stmts, pop_terms=(); obs_n=nothing, ran_terms=(), direct_terms=(), target=nothing, group_block_lookup=Dict(), term_overrides=Dict{Symbol,Any}()) =
    _sb_maybe_push_col!(cols, _sb_predictor_col(t, data, stmts, pop_terms; obs_n, ran_terms, direct_terms, target, group_block_lookup, term_overrides))
_sb_pop_cols_expr!(cols, ::typeof(&), t, data, stmts, pop_terms=(); kwargs...) =
    _sb_product_cols!(cols, t, data, stmts)

# The columns of one `a & b` term, coded as the formula settled it
# (`_BRMProductCoding`): the shared design's, with their fitted records. A product
# with a completed covariate is a Stan expression and expands here instead.
function _sb_product_cols!(cols, t::ExprColumn, data, stmts)
    length(getargs(t)) == 2 || error(
        "sbimpl: interaction `&` expects exactly 2 operands, got $(length(getargs(t)))")
    columns = _sb_term_refs_mi(t) ? nothing : _sb_population_columns(data)(t)
    isnothing(columns) && return _sb_interaction_cols!(cols, t, data, stmts)
    for column in columns
        push!(cols, _sb_shared_population_column!(data, column))
    end
    cols
end

# The product of every column of the one operand with every column of the other.
# Observed operands are materialised at walker time. Completed covariates remain
# Stan expressions, multiplied by observed vectors or factor indicators before
# their column references enter the downstream design matrix.
function _sb_interaction_cols!(cols, t::ExprColumn, data, stmts;
                               coding=_brm_product_coding(t))
    left, right = map(getargs(t)) do operand
        _sb_interaction_operand(operand, data, stmts, coding)
    end
    for l in left, r in right
        # The continuous operand comes first in the name, whatever the order.
        (l, r) = l.kind === :cat && r.kind === :cont ? (r, l) : (l, r)
        _sb_interaction_product!(cols, data, stmts, Symbol(:int_, l.name, :_x_, r.name),
            l.name, l.vec, r.name, r.vec; continuous=l.kind === r.kind === :cont)
    end
    cols
end

struct _SBInteractionValue{T}
    expression::T
end

# One operand of `&` as the columns it stands for: itself, or the indicators
# `<g>_lvl_<k>` of a factor's coded levels.
function _sb_interaction_operand(t::NamedColumn, data, _stmts, coding)
    if _sb_term_refs_mi(t)
        _sb_term_refs_param(t) && error(
            "sbimpl: interaction operand `$(name(t))` references a sampled coefficient")
        return [(; kind=:cont, name=name(t), vec=_SBInteractionValue(name(t)))]
    end
    d_raw = parent(t)
    d = _as_data_column(d_raw)
    isnothing(d) && error(
        "sbimpl: interaction operand `$(name(t))` must be a raw data column, got $(typeof(d_raw))"
    )
    v = parent(d)
    _brm_is_categorical_data(v) && return _sb_interaction_indicators(t, data, coding)
    rv = _as_real_vec(v)
    isnothing(rv) && error("sbimpl: interaction operand `$(name(t))` has unsupported eltype $(eltype(v))")
    [(; kind=:cont, name=name(t), vec=collect(Float64, rv))]
end
function _sb_interaction_indicators(t, data, coding)
    columns = _sb_population_columns(data)(t; cellmeans=_brm_codes_every_level(coding, t))
    map(columns) do column
        (; kind=:cat, name=_sb_shared_population_column!(data, column), vec=column.values)
    end
end
# A transformed raw-data term (for example `zscale(math)`) first uses the
# ordinary predictor-term lowering. Pure/data-derived terms leave a concrete
# vector in `data`; parameter-owning terms (`mo`, `me`, `s`, `gp`, `ar`, ...)
# return a Stan variable name instead and are rejected below. This keeps
# transformed interactions on the same fit/reprocess constants as their
# standalone term without ever snapshotting a latent parameter as data.
function _sb_interaction_operand(t::ExprColumn, data, stmts, coding)
    if _brm_is_product(t)
        return map(_sb_interaction_cols!(Any[], t, data, stmts; coding)) do col
            (; kind=:cont, name=col, vec=get(() -> _SBInteractionValue(col), data, col))
        end
    end
    isnothing(_brm_categorical_term_block(t)) || return _sb_interaction_indicators(t, data, coding)
    if _sb_term_refs_mi(t)
        _sb_term_refs_param(t) && error(
            "sbimpl: interaction operand `$(getf(t))(...)` references a sampled coefficient")
        col_name = _sb_predictor_col(t, data, stmts)
        return [(; kind=:cont, name=col_name, vec=_SBInteractionValue(col_name))]
    end
    col_name = _sb_predictor_col(t, data, stmts)
    haskey(data, col_name) || error(
        "sbimpl: interaction operand `$(getf(t))(...)` is parameter-owning, not a data-materialized transform; ",
        "supported transformed operands include `zscale`, `standardize`, `center`, `protect`, ",
        "and pure expressions in raw data columns"
    )
    v = data[col_name]
    rv = _as_real_vec(v)
    isnothing(rv) && error(
        "sbimpl: transformed interaction operand `$col_name` has unsupported eltype $(eltype(v))"
    )
    [(; kind=:cont, name=col_name, vec=collect(Float64, rv))]
end
_sb_interaction_operand(t, _data, _stmts, _coding) = error(
    "sbimpl: interaction operand must be a raw-data NamedColumn or data-materialized ExprColumn, got $(typeof(t)); ",
    "interactions with parameter-owning terms such as `mo` / `me` / `s` / `gp` / `ar` are not supported"
)

# The recorded interactions, each after the ones it multiplies.
function _sb_interaction_order(preproc)
    order, seen = Symbol[], Set{Symbol}()
    function visit(key)
        entry = get(preproc, key, nothing)
        (isnothing(entry) || entry.kind !== :interaction || key in seen) && return nothing
        push!(seen, key)
        foreach(visit, entry.raw_ref)
        push!(order, key)
        nothing
    end
    foreach(visit, keys(preproc))
    order
end

# Static interactions retain their fitted preprocessing. Completed operands
# stay model expressions; only an observed operand or contrast enters data.
function _sb_interaction_product!(cols, data, _stmts, cn,
        left, l::AbstractVector, right, r::AbstractVector; continuous=false)
    data[cn] = l .* r
    continuous && _sb_record_preproc!(data, cn,
        PreprocEntry(:interaction, nothing, (left, right), false))
    push!(cols, cn)
end
function _sb_interaction_product!(cols, data, stmts, cn, left, l, right, r;
        continuous=false)
    lhs = _sb_interaction_value!(data, left, l)
    rhs = _sb_interaction_value!(data, right, r)
    _sb_mi_predictor_assignment!(stmts, cn, Expr(:call, Symbol(".*"), lhs, rhs))
    push!(cols, cn)
end
_sb_interaction_value!(_data, _name, v::_SBInteractionValue) = v.expression
_sb_interaction_value!(data, name, v::AbstractVector) = (data[name] = v; name)

# Predictor column emitter. `stmts` is threaded in so terms that need their own
# `~` statement (e.g. `mo(c)`) can push before returning their column symbol.
# Integer `1` -> intercept, NamedColumn -> reference by name, ExprColumn(mo, c)
# -> submodel-sampled contrast column.
_sb_predictor_col(t::Int, data, _stmts, pop_terms=(); obs_n::Union{Symbol,Nothing}=nothing, ran_terms=(), direct_terms=(), group_idx=nothing, target=nothing, kwargs...) = begin
    t == 1 || error("sbimpl: integer term must be `1` for intercept, got `$t`")
    # Five-tier length probe, in priority order:
    #   1. A data-backed peer in the same formula's terms (`_sb_n_obs_probe`).
    #      Deterministic for any mixed-intercept formula like `y ~ 1 + x`.
    #   1b. A data-backed column NESTED inside one of those terms
    #      (`_sb_n_obs_probe_deep`). A formula whose population terms are ALL
    #      wrapped — `loc ~ 1 + mo(diet) + hsgp(x)` — has no top-level peer, so
    #      tier 1 returns nothing even though the formula names its own row axis
    #      plainly. Tiers 2 and 3 then guess an axis, which is right only while
    #      every frame in the model has the same length: an intercept on a
    #      SECONDARY frame (`ragged(x, group)`) got `rep_vector(1., num_elements(weight))`
    #      — the SUBJECT axis — inside an `X` matrix sized by the event axis.
    #      stanc accepts that (both extents are runtime), so it fails as a
    #      dimension error at instantiation rather than at lowering.
    #   1d. A CATEGORICAL peer in the same formula (`direct_terms`). The term
    #      classifier (`_sb_classify_term!`) routes a bare integer-backed
    #      `NamedColumn` — `log(y_scale) ~ 1 + source` — into `direct_terms`,
    #      not `pop_terms`, because it expands to dummy columns. Tiers 1/1b see
    #      only `pop_terms`, so before this tier `pop_terms == [1]` and every
    #      deterministic probe came up empty even though the formula names its
    #      row axis in plain sight. On a multi-axis model that then hit tier 3
    #      and refused, telling the user to add a group term when `source` was
    #      already right there (reported against a downstream PKPD consumer).
    #      Uses the tier-1b probe rather than tier 1a's: a direct term may be
    #      backed by STRINGS, and `_sb_n_obs_probe` would hand back that raw
    #      name unguarded, emitting `num_elements(<string column>)` — which
    #      StanBlocks cannot type. `_sb_n_obs_probe_deep`'s live-numeric-vector
    #      guard admits the integer case and correctly skips the string one.
    #   1c. The formula's own GROUP term (`_sb_group_n_obs_probe`). A formula
    #      whose only population term IS the intercept — `log_ka ~ 1 + (1|p|subject)`
    #      — has no top-level peer for tier 1 and nothing wrapped for tier 1b,
    #      yet it still names its row axis unambiguously: the grouping factor
    #      IS the frame, so its per-row index column has exactly this formula's
    #      length. Deterministic, and it cannot pick a wrong frame the way
    #      tiers 2/3 can. This is the two-axis (`ragged(x, group)`) failure of
    #      tier 1b in the OPPOSITE direction: the per-SUBJECT `log_ka` was
    #      sized off an EVENT-axis column found in hash order, so
    #      `pop_log_ka + r_log_ka_p_subject` added an 11-vector to a 2-vector
    #      and every log-density evaluation threw (snag
    #      `two-axis-brm-an-9881c01b`, reported by a downstream PKPD consumer).
    #      Deliberately ranked BELOW tiers 1/1b rather than ahead of them: a
    #      population peer in the same formula is on that same row axis by
    #      construction, so promoting the group probe would rewrite the emitted
    #      extent for every ordinary mixed model (`y ~ 1 + x + (1|g)`) while
    #      fixing nothing.
    #      A caller EMITTING a ranef block's Z columns passes `group_idx`
    #      directly instead: it already holds the block's per-row index, and a Z
    #      column's row axis is the grouping factor's by construction. The two
    #      spellings are the same tier and never both apply — the population
    #      path has `ran_terms` and no `group_idx`, the ranef path the reverse.
    #   2. The observation column threaded from the likelihood walker
    #      (`obs_n`). Covers purely-intercept formulas like `loc ~ 1` whose
    #      length matches the observed `~` target consuming `loc`, including an
    #      `mi(y)` target, whose row count `_sb_observation_extent!` binds.
    #   2b. The per-row level index `<c>_idx` of a categorical peer whose raw
    #      levels are not numeric (a string-leveled `CategoricalVector`), which
    #      tier 1d's numeric guard rightly skips. Its own block emits that index
    #      (`_sb_emit_cat!`) with this formula's row count, so a no-group-term
    #      predictor such as `slope ~ 1 + indication`, read as `slope[i]` in a
    #      plate, names its axis without a zero `offset(...)` witness (snag
    #      `axis-witness-and-6a7991c9`). Ranked below 1c and 2 so every
    #      program those tiers already size keeps its emitted extent.
    #   3. Hash-order fallback (`_sb_any_data_symbol`). Last resort; lossy
    #      for composite models with multi-length data and reachable only
    #      when none of (1), (1b), (1d), (1c), (2) or (2b) yields a name — i.e.
    #      a formula whose ONLY term is the intercept (no covariate of any
    #      kind, no group term) and whose target no observed likelihood
    #      references. A formula naming any data column resolves above.
    probe = _sb_n_obs_probe(pop_terms)
    # Tier 1a is unguarded: keep it only when it named a live numeric datum,
    # else fall through to the numeric-guarded tiers (a raw categorical/string
    # peer must not become `num_elements(<non-numeric>)`).
    isnothing(probe) || _sb_probe_is_live_numeric(data, probe) || (probe = nothing)
    isnothing(probe) && (probe = _sb_n_obs_probe_deep(pop_terms, data))
    isnothing(probe) && (probe = _sb_n_obs_probe_deep(direct_terms, data))
    isnothing(probe) && (probe = group_idx)
    isnothing(probe) && (probe = _sb_group_n_obs_probe(data, ran_terms))
    isnothing(probe) && !isnothing(obs_n) && (probe = _sb_observation_extent!(data, obs_n))
    isnothing(probe) && (probe = _sb_cat_index_probe(direct_terms))
    isnothing(probe) && (probe = _sb_any_data_symbol(data, target))
    probe_value = get(data, probe, nothing)
    extent = probe_value isa Integer && !(probe_value isa Bool) ?
        probe : :(num_elements($probe))
    :(rep_vector(1., $extent))
end

# Tier 2's observation source, as something the Stan data holds. An `mi(y)`
# column never reaches the data as itself (its observation is emitted as
# observed values plus missing coordinates), so an intercept-only predictor
# that only such an observation sizes binds `y`'s row count as `n_rows_y`,
# which replay recomputes from `y`'s length (`:axis_extent`).
function _sb_observation_extent!(data, source::Symbol)
    haskey(data, source) && return source
    rows = get(get(data, _SB_SKIPPED_ROWS_KEY, Dict{Symbol,Int}()), source, nothing)
    isnothing(rows) && return source
    extent = Symbol(:n_rows_, source)
    get(data, extent, rows) === rows || error(
        "sbimpl: data column `$extent` collides with the row count BRM binds for ",
        "`mi($source)`; rename that column")
    data[extent] = rows
    _sb_record_preproc!(data, extent, PreprocEntry(:axis_extent, nothing, source, false))
    extent
end
_sb_predictor_col(t::NamedColumn, data, _stmts, _pop_terms=(); kwargs...) = _predictor_col_for(t, parent(t), data)

# If the named column was already bound earlier in the walker (e.g.
# `ftime ~ time_course(...)` emitted a `ftime ~ _sb_time_course(...)` stmt),
# its parent is the sampling ExprColumn rather than a raw data column --
# just reference the Stan variable by name.
_predictor_col_for(t, ::ExprColumn, _) = name(t)
function _predictor_col_for(t, d::DataColumn, data)
    v = parent(d)
    rv = _as_real_vec(v)
    isnothing(rv) && error("sbimpl: non-numeric predictor `$(name(t))` not supported yet (wrap in `categorical(…)` once we add it)")
    data[name(t)] = collect(Float64, rv)
    name(t)
end
_predictor_col_for(t, d, _) = error("sbimpl: expected data-backed NamedColumn for `$(name(t))`, got $(typeof(d))")
_sb_predictor_col(t::ExprColumn, data, stmts, _pop_terms=(); kwargs...) = _sb_predictor_term!(stmts, data, getf(t), t; kwargs...)
_sb_predictor_col(t, _data, _stmts, _pop_terms=(); kwargs...) = error("sbimpl: unsupported predictor term $(typeof(t)): $t")

# The levels and codes of a `mo(c)` or `mo1(c)` term. The FITTED level set
# drives the increment-simplex dimension. On a frozen resample re-emission it
# comes from the recorded `PreprocEntry(:mo)`, so a prediction frame carrying
# only a SUBSET of the training levels keeps the fitted `simplex[n_levels-1]`
# rather than shrinking it and indexing a frozen `<c>_idx` code past the simplex
# (snag reprocess-freeze-80ddd7e4).
function _sb_monotonic_state(data, t, target, inner_name, raw, idx_name)
    frozen = _sb_frozen_preproc_entry(data, idx_name, :mo, inner_name)
    isnothing(frozen) && return _brm_prepare_term(t, target,
        (; data=Dict{Symbol,Any}(inner_name => raw)))
    levels = frozen.const_
    _BRMPreparedTerm(getf(t), inner_name,
        (; target, levels, idx=_brm_apply_levels(levels, raw),
         alpha=ones(length(levels) - 1)), (inner_name,))
end

# Monotonic-effect predictor: emit `<mo> ~ _sb_mo(; x=<c>_idx)` and return
# `<mo>` as the column. Scope: single NamedColumn inner arg backed by raw
# data. Other wrapped terms dispatch to their own methods below.
# Carrier disambiguation follows `s`/`gp`/`hsgp`: the first `mo(c)` keeps the
# historical `mo_<c>` binding, while a repeat of the same column — in another
# predictor or twice in one — takes `mo_<target>_<c>` (+ serial), so every
# occurrence owns an independent increment simplex (brms semantics; snag
# mo-term-in-sever-fe459870). The `<c>_idx` data key stays shared: it carries
# the same codes for every occurrence (the categorical `<c>_idx` precedent).
# `target === nothing` is label-derivation mode (`popcoefnames` and
# `ranefcoefnames`, which drive this emitter without a target): the returned
# `mo_<c>` is the STABLE PUBLIC beta label, never a minted carrier — real emission
# always passes `target`. A name needs no prior, and the prior's submodel exists
# only with StanBlocks loaded, so this mode returns before building it.
_sb_predictor_term!(stmts, data, ::typeof(mo), t;
                    term_overrides=Dict{Symbol,Any}(), target=nothing,
                    term_scope::Symbol=:population, kwargs...) = begin
    inner_name, raw = _sb_inner_data(:mo, only(getargs(t)))
    idx_name = Symbol(inner_name, :_idx)
    prepared = _sb_monotonic_state(data, t, :__sb_term__, inner_name, raw, idx_name)
    levels = prepared.state.levels
    n_levels = length(levels)
    col_name = isnothing(target) ? Symbol(:mo_, inner_name) :
        last(_sb_unique_structured_term_names(
            stmts, :mo, string(inner_name), target; data, term=t, scope=term_scope))
    if n_levels < 2
        # Single-level factor: 0 increments -> the free-beta monotonic effect is
        # identically 0. Contribute NO column (returning `nothing`, which
        # `_sb_pop_cols!` / the ranef collector drop), so there is no free `beta`
        # and no `simplex[0]` (which Stan rejects). A K=1 `mo(c)` therefore
        # vanishes like a K=1 nominal factor: `mu ~ 1 + mo(c)` degenerates to
        # `mu ~ 1`. Sb is never asked to be clever about the degenerate simplex.
        return nothing
    end
    data[idx_name] = prepared.state.idx
    _sb_record_preproc!(data, idx_name, PreprocEntry(:mo, levels, inner_name, true))
    isnothing(target) && return col_name
    prior = _sb_mo_prior_plan(term_overrides, t, levels, data, col_name, inner_name)
    push!(stmts, Expr(:call, :~, col_name,
        _sb_term_model_call(prior.model, term_overrides, t;
                            x=idx_name, alpha=prior.alpha)))
    col_name
end
# Measurement-error predictor `me(x_obs, sd_x)`: emit a submodel that allocates
# a length-N latent `me_<x>` with prior std_normal and an observation
# likelihood `x_obs ~ normal(me_<x>, sd_x)`. Returns `me_<x>` as the predictor
# column so popefs supplies a free beta. `sd_x` must be a positive constant;
# per-row error sizes would require a vector kwarg and a tweaked submodel.
# Without a `target` it returns the name alone, as `mo` does.
_sb_predictor_term!(stmts, data, ::typeof(me), t;
                    term_overrides=Dict{Symbol,Any}(), target=nothing, kwargs...) = begin
    args = getargs(t)
    length(args) == 2 || error("sbimpl: `me(x, sd)` expects 2 args, got $(length(args))")
    inner, sd_arg = args
    xname, raw = _sb_inner_data(:me, inner)
    prepared = _brm_prepare_term(t, :__sb_term__,
        (; data=Dict{Symbol,Any}(xname => raw)))
    sd_arg = prepared.state.sd_x
    data[xname] = prepared.state.x_obs
    _sb_record_latent_rows!(data, :me, (xname,), (prepared.state.x_obs,))
    sd_name = Symbol(:sd_, xname)
    data[sd_name] = Float64(sd_arg)
    col_name = Symbol(:me_, xname)
    isnothing(target) && return col_name
    prior = _sb_me_submodel(term_overrides, t)
    stmt = Expr(:call, :~, col_name,
        _sb_term_model_call(prior.model, term_overrides, t;
                            x_obs=xname, sd_x=sd_name, prior.kwargs...))
    # One latent true covariate may feed several design collectors. In
    # particular, `me(x, sd)` can be both a population effect and a random
    # slope; those collectors share `stmts`, so reuse an exact earlier
    # submodel call instead of asking StanBlocks to bind the same return twice.
    already_emitted = any(stmts) do held
        held isa Expr && held.head === :call && length(held.args) >= 2 &&
            held.args[1] === :~ && held.args[2] === col_name
    end
    already_emitted || push!(stmts, stmt)
    col_name
end


# Predictor-side `interval_censored(x; upper=lloq, lower=0)`. `x` is the
# observed covariate: `x == lloq` marks a BLOQ row and `x > lloq` is exact.
# BLOQ rows get one latent coordinate in `(lower, lloq)`; no flag is needed.
# The derived-data key is also the idempotence marker: a term used for both the
# population slope and `(… | group)` random slope must own ONE latent vector,
# with both design matrices referencing the same merged predictor.
_sb_predictor_term!(stmts, data, ::typeof(interval_censored), t;
                    term_overrides=Dict{Symbol,Any}(), kwargs...) = begin
    args = getargs(t)
    kw = getkwargs(t)
    length(args) == 1 || error(
        "sbimpl: predictor `interval_censored(x; upper=lloq)` expects one " *
        "positional observed-covariate column, got $(length(args))")
    (haskey(kw, :upper) && all(k -> k in (:lower, :upper), keys(kw))) || error(
        "sbimpl: predictor `interval_censored(x; upper=lloq)` requires `upper` " *
        "and accepts only the optional numeric `lower`; got " *
        "$(collect(keys(kw)))")
    x_name, x_raw = _sb_inner_data(:interval_censored, only(args))
    upper_name, upper_raw = _sb_inner_data(:interval_censored, kw.upper)
    lower = get(kw, :lower, 0.0)
    lower isa Real || error(
        "sbimpl: predictor `interval_censored($x_name; ...)` expects a numeric " *
        "constant for `lower`, got $(typeof(lower))")
    suffix = Symbol(x_name, :_, upper_name)
    exact_key = Symbol(:icp_exact_, suffix)
    lower_key = Symbol(:icp_lower_, suffix)
    upper_key = Symbol(:icp_upper_, suffix)
    exact_index_key = Symbol(:Jexact_, suffix)
    interval_index_key = Symbol(:Jinterval_, suffix)
    col_name = Symbol(:interval_censored_, suffix)

    # Population terms emit before random effects. Reusing the same term in a
    # random slope therefore returns the already-owned latent predictor rather
    # than duplicating its prior/submodel statement.
    haskey(data, exact_key) && return col_name

    plan = _sb_interval_censored_predictor_plan(
        x_name, x_raw, upper_name, upper_raw, lower)
    data[exact_key] = plan.x_exact
    data[lower_key] = plan.x_lower
    data[upper_key] = plan.x_upper
    data[exact_index_key] = plan.Jexact
    data[interval_index_key] = plan.Jinterval
    _sb_record_preproc!(data, exact_key, PreprocEntry(
        :interval_censored_predictor,
        (; lower=Float64(lower), lower_key, upper_key, exact_index_key,
           interval_index_key),
        (x_name, upper_name), true))
    _sb_record_latent_rows!(data, :interval_censored, (x_name, upper_name),
        (_sb_censoring_limits((x_name, upper_name), x_raw, upper_raw),))

    loc, scale = _sb_me_latent_args(term_overrides, t)
    push!(stmts, :($col_name ~ _sb_interval_censored_predictor(;
        x_exact=$exact_key, x_lower=$lower_key, x_upper=$upper_key,
        Jexact=$exact_index_key, Jinterval=$interval_index_key,
        x_true_loc=$loc, x_true_scale=$scale)))
    col_name
end
# Penalized thin-plate predictor `s(x)`. Fits a frozen rank-10 TPS eigenbasis
# from the raw training column, then stashes its one-column (centered linear)
# null-space matrix and eight-column penalty-whitened range matrix as Stan
# data. `_sb_s` owns the flat linear coefficient, penalized coefficients, and
# smoothing SD; the returned contribution is a direct summand (no extra
# `popefs` beta). Only the default basis is supported -- `bs` and
# `k=`/`knots=` are follow-ons.
# Carriers disambiguate like `gp`/`hsgp`: the first `s(x)` keeps the
# historical `s_<x>` names, while a repeat of the same column -- in another
# predictor or twice in one -- takes `s_<target>_<x>` (+ serial).
_sb_predictor_term!(stmts, data, ::typeof(s), t;
                    term_overrides=Dict{Symbol,Any}(), target=nothing,
                    mod::Module=@__MODULE__, term_scope::Symbol=:population,
                    kwargs...) = begin
    args = getargs(t)
    length(args) == 1 || error("sbimpl: `s(x)` expects 1 positional arg, got $(length(args))")
    isempty(getkwargs(t)) || error("sbimpl: `s(x)` does not support keyword arguments yet")
    xname, raw = _sb_inner_data(:s, only(args))
    v = _sb_real_vec(:s, xname, raw)
    suffix, col_name = _sb_unique_structured_term_names(stmts, :s, string(xname), target;
                                                        data, term=t, scope=term_scope)
    Xnull_name = Symbol(:Xnull_, suffix)
    Zpen_name = Symbol(:Zpen_, suffix)
    frozen = _sb_frozen_preproc_entry(data, Xnull_name, :spline, xname)
    prepared = if isnothing(frozen)
        _brm_prepare_term(t, :__sb_term__,
            (; data=Dict{Symbol,Any}(xname => raw)))
    else
        Xnull, Zpen = _brm_apply_spline(frozen.const_.fit, v)
        _BRMPreparedTerm(s, xname,
            (; target=:__sb_term__, fit=frozen.const_.fit, Xnull, Zpen,
             sd_prior=ExprColumn(Normal, 0.0, 1.0)),
            (xname,))
    end
    fit = prepared.state.fit
    Xnull = prepared.state.Xnull
    Zpen = prepared.state.Zpen
    data[Xnull_name] = Xnull
    data[Zpen_name] = Zpen
    # Frozen training centers/eigenbasis → fixed dimension. Reprocess evaluates
    # both matrices at new x values against these constants.
    _sb_record_preproc!(data, Xnull_name,
        PreprocEntry(:spline, (; fit, zpen_key=Zpen_name), xname, false))
    prior = _sb_term_sd_submodel(term_overrides, t; mod, data, stem=col_name)
    prior_kwargs = Any[Expr(:kw, :Xnull, Xnull_name), Expr(:kw, :Zpen, Zpen_name)]
    append!(prior_kwargs, (Expr(:kw, k, v) for (k, v) in pairs(prior.kwargs)))
    push!(stmts, Expr(:call, :~, col_name,
        Expr(:call, prior.model, Expr(:parameters, prior_kwargs...))))
    col_name
end

# Two-margin tensor-product cubic-regression spline. The Julia-side fit records
# the marginal knot/penalty decomposition and training centering constants;
# `_sb_t2` owns the three unpenalized NN coefficients plus independent RR/RN/NR
# smoothing scales and standardized range coefficients. It is therefore a
# direct summand, never multiplied by an additional `popefs` beta.
_sb_predictor_term!(stmts, data, ::typeof(t2), t;
                    target::Union{Symbol,Nothing}=nothing,
                    term_overrides=Dict{Symbol,Any}(), mod::Module=@__MODULE__,
                    kwargs...) = begin
    args = getargs(t)
    length(args) == 2 || error(
        "sbimpl: `t2(x, z)` expects exactly 2 positional margins, got $(length(args))")
    kw = getkwargs(t)
    _check_term_kwargs(t2, kw)
    k, _, _ = _brm_t2_options(kw)
    names, axes = _sb_gp_axes(:t2, args)
    axes_suffix = join(string.(names), "_")
    suffix = isnothing(target) ? axes_suffix : string(target, "_", axes_suffix)
    Xfixed_name = Symbol(:Xfixed_t2_, suffix)
    Zrr_name = Symbol(:Zrr_t2_, suffix)
    Zrn_name = Symbol(:Zrn_t2_, suffix)
    Znr_name = Symbol(:Znr_t2_, suffix)
    frozen = _sb_frozen_preproc_entry(
        data, Xfixed_name, :tensor_spline, names)
    prepared = if isnothing(frozen)
        term_data = Dict{Symbol,Any}(names[1] => axes[1], names[2] => axes[2])
        _brm_prepare_term(t, something(target, :__sb_term__), (; data=term_data))
    else
        Xfixed, Zrr, Zrn, Znr =
            _brm_apply_t2(frozen.const_.fit, axes[1], axes[2])
        _BRMPreparedTerm(t2, names,
            (; target=something(target, :__sb_term__), fit=frozen.const_.fit,
             Xfixed, Zrr, Zrn, Znr,
             sd_priors=ntuple(_ -> ExprColumn(Normal, 0.0, 1.0), 3)), names)
    end
    fit = prepared.state.fit
    Xfixed = prepared.state.Xfixed
    Zrr = prepared.state.Zrr
    Zrn = prepared.state.Zrn
    Znr = prepared.state.Znr
    data[Xfixed_name] = Xfixed
    data[Zrr_name] = Zrr
    data[Zrn_name] = Zrn
    data[Znr_name] = Znr
    _sb_record_preproc!(data, Xfixed_name, PreprocEntry(:tensor_spline,
        (; fit, zrr_key=Zrr_name, zrn_key=Zrn_name, znr_key=Znr_name,
         setting_fields=_brm_setting_fields(getkwargs(t), (:k,))),
        names, false))
    col_name = Symbol(:t2_, suffix)
    prior = _sb_term_sd_submodel(term_overrides, t; mod, data, stem=col_name)
    prior_kwargs = Any[
        Expr(:kw, :Xfixed, Xfixed_name), Expr(:kw, :Zrr, Zrr_name),
        Expr(:kw, :Zrn, Zrn_name), Expr(:kw, :Znr, Znr_name)]
    append!(prior_kwargs, (Expr(:kw, k, v) for (k, v) in pairs(prior.kwargs)))
    push!(stmts, Expr(:call, :~, col_name,
        Expr(:call, prior.model, Expr(:parameters, prior_kwargs...))))
    col_name
end

# Return a stable axis-derived name for the first structured term, then scope
# only collisions by predictor. This preserves every historical single-term
# spelling while allowing two distributional predictors to use the same axis.
# `tail` is the fixed ending of the carrier (`_by_<g>` for a grouped `hsgp`):
# the collision check is on the carrier actually bound, `<family>_<suffix><tail>`,
# and the returned suffix excludes it. `scope` is the occurrence's
# `term_scope` (`_sb_record_term_binding!`).
function _sb_unique_structured_term_names(stmts, family::Symbol,
                                          suffix::AbstractString, target;
                                          tail::AbstractString="", data=nothing, term=nothing,
                                          scope::Symbol=:population)
    function recorded(suffix, col)
        if data !== nothing && term !== nothing && target !== nothing
            _sb_record_term_binding!(data, col, target, term; scope)
        end
        String(suffix), col
    end
    bound(name) = any(stmts) do stmt
        Meta.isexpr(stmt, :call) && length(stmt.args) >= 2 && stmt.args[1] === :~ &&
            _sb_plan_lhs_name(stmt.args[2]) === name
    end
    col = Symbol(family, :_, suffix, tail)
    bound(col) || return recorded(suffix, col)
    stem = string(something(target, :term), "_", suffix)
    candidate = stem
    serial = 2
    while bound(Symbol(family, :_, candidate, tail))
        candidate = string(stem, "_", serial)
        serial += 1
    end
    recorded(candidate, Symbol(family, :_, candidate, tail))
end

# `gp(x...)` is the exact GP term. It records an N x d predictor matrix and
# delegates covariance construction + non-centred sampling to `_sb_gp` (one
# shared length scale) or `_sb_gp_aniso` (one per axis).
_sb_predictor_term!(stmts, data, ::typeof(gp), t; group_block_lookup=Dict(),
                    term_overrides=Dict{Symbol,Any}(), target=nothing,
                    term_scope::Symbol=:population, kwargs...) = begin
    args = getargs(t); kw = getkwargs(t)
    _check_term_kwargs(gp, kw)
    names, axes = _sb_gp_axes(:gp, args)
    suffix, col_name = _sb_unique_structured_term_names(
        stmts, :gp, join(string.(names), "_"), target; data, term=t, scope=term_scope)
    X_name = Symbol(:X_gp_, suffix)
    term_data = Dict{Symbol,Any}(names[j] => axes[j] for j in eachindex(names))
    prepared = _brm_prepare_term(
        t, something(target, :__sb_term__), (; data=term_data))
    data[X_name] = prepared.state.X
    _sb_record_preproc!(data, X_name, PreprocEntry(:gp, nothing, names, false))
    _sb_record_latent_rows!(data, :gp, Tuple(names), Tuple(axes))
    jitter = prepared.state.jitter
    cov = prepared.state.cov
    if cov === :periodic
        length(names) == 1 || error(
            "sbimpl: `gp(...; cov=:periodic)` supports exactly one axis, got " *
            "$(length(names))")
        _brm_gp_iso(kw, :gp) || error(
            "sbimpl: `gp(...; cov=:periodic)` has one axis and one length " *
            "scale; `iso=false` has no meaning here")
        period = prepared.state.period
        submodel = _sb_gp_submodel_expr(:_sb_gp_periodic, term_overrides, t)
        push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
            submodel, term_overrides, t; data, stem=col_name, X=X_name, jitter, period)))
        return col_name
    end
    submodel = _sb_gp_submodel_expr(
        prepared.state.iso ? :_sb_gp : :_sb_gp_aniso, term_overrides, t)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, X=X_name, jitter)))
    col_name
end

# `hsgp(x...; k, c, by, iso, domain, orthogonal_to)` is the Hilbert-space
# approximation. Raw axes retain the historical Julia-precomputed basis.
# A one-dimensional model-derived axis instead evaluates that basis inside Stan
# and therefore requires an explicit fixed domain.
function _sb_hsgp_fit_for_emission(data, key, names, axes, K, c, iso,
                                   domain_fits, orthogonal_to, options, mask)
    frozen = _sb_frozen_preproc_entry(data, key, :hsgp, names)
    fitted_axes = _brm_hsgp_masked_axes(axes, mask)
    # Fit the fresh basis LAZILY — only when there is no frozen entry to return.
    # A constant prediction axis (e.g. a fixed future dose) trips `_brm_fit_hsgp`'s
    # degeneracy check, so evaluating it eagerly crashed frozen CV-template
    # re-emission even though `const_.fits` is what gets returned. (`f5a177d`
    # had this lazy; `2e929f7` regressed it while threading in `domain_fits`.)
    if isnothing(frozen)
        _sb_hsgp_check_explicit_domain(domain_fits, fitted_axes)
        _brm_check_hsgp_anchor(domain_fits, options.anchor; prefix="sbimpl")
        fits = isnothing(domain_fits) ?
            _brm_fit_hsgp(fitted_axes, K, c; anchor=options.anchor) : domain_fits
        return (; fits, support=_brm_hsgp_support(fitted_axes, fits), axes,
                projection=nothing)
    end
    const_ = frozen.const_
    frozen_domain = get(const_, :domain_fits, nothing)
    frozen_orthogonal = get(const_, :orthogonal_to, nothing)
    (const_.K == K && const_.c == c && const_.iso == iso &&
     frozen_domain == domain_fits && frozen_orthogonal === orthogonal_to &&
     get(const_, :anchor, nothing) == options.anchor &&
     get(const_, :extrapolate, :error) === options.extrapolate &&
     get(const_, :rows_source, nothing) === _sb_hsgp_rows_source(options)) || error(
        "sbimpl: resample replay: fitted HSGP configuration for `$key` no " *
        "longer matches the re-emitted formula")
    # The re-emitted axes are replay values on the frozen basis.
    support = get(const_, :support, nothing)
    isnothing(support) && (support = _brm_hsgp_support(fitted_axes, const_.fits))
    evaluated = _brm_hsgp_replay_axes(axes, const_.fits, support,
        options.extrapolate, mask; prefix="sbimpl: resample replay", names,
        fixed_domain=!isnothing(domain_fits))
    projection = _brm_hsgp_frozen_projection(const_, orthogonal_to;
                                             prefix="sbimpl: resample replay")
    (; fits=const_.fits, support, axes=evaluated, projection)
end

_sb_hsgp_rows_source(options) =
    isnothing(options.rows) ? nothing : name(_sb_named_inner(:hsgp, options.rows))

# The `group` a `by=` HSGP's projection reads (`_brm_hsgp_projection_group`):
# the grouping index the term reads and the levels its `:group_index` record
# holds. `level_index` names both keys; `nothing` for a term without a
# projection.
_sb_hsgp_projection_group(_data, ::Nothing) = nothing
function _sb_hsgp_projection_group(data, level_index::NamedTuple)
    recorded = get(data, _SB_PREPROC_KEY, nothing)
    recorded isa _SBPreprocContext && (recorded = recorded.recorded)
    entry = recorded isa AbstractDict ? get(recorded, level_index.idx_key, nothing) : nothing
    isnothing(entry) && error(
        "sbimpl: internal error — grouping index `$(level_index.idx_key)` has no record")
    (; idx=data[level_index.idx_key], entry.const_.levels)
end

# Replay needs the options next to the frozen fit; a term that uses none of
# them records nothing new, so its preprocessing record is unchanged.
# An SBBRMI replay keeps a term's fitted basis, which its settings sized; data
# whose setting field holds another value asks for another basis. The Stan
# program does not depend on these values, so a new build from that data
# compiles the same program.
function _sb_check_replay_settings(df, term::Symbol, fields)
    for (field, fitted) in fields
        _brm_df_has_column(df, field) || continue
        fresh = _brm_df_column(df, field)
        isequal(fresh, fitted) || throw(ArgumentError(
            "sbimpl: `$term(...)` reads `$field`: the new data holds $field = " *
            "$(repr(fresh)), but the fit used $field = $(repr(fitted)). An SBBRMI " *
            "replay keeps the fitted $term; build a new SBBRMI from the new data " *
            "(its Stan program is the same)"))
    end
end

function _sb_hsgp_option_const(options, support)
    out = (;)
    isempty(options.setting_fields) ||
        (out = merge(out, (; setting_fields=options.setting_fields)))
    isnothing(options.anchor) || (out = merge(out, (; anchor=options.anchor)))
    options.extrapolate === :clamp &&
        (out = merge(out, (; extrapolate=:clamp, support)))
    isnothing(options.rows) || (out = merge(out, (; rows_source=_sb_hsgp_rows_source(options))))
    out
end

# A floor-marked explicit length-scale prior must leave the fitted floor below
# its upper bound (decision 0ddmtf8). Returns what a fresh `reprocess` needs to
# re-check a re-derived floor; every other prior records nothing new, so its
# preprocessing record is unchanged.
function _sb_hsgp_floor_check(term_overrides, t, floor, geometry, remedy)
    cfg = _sb_term_cfg(term_overrides, t, :length_scale)
    (isnothing(cfg) || _sb_known_cfg(cfg) || _sb_derived_cfg(cfg)) && return (;)
    source = _brm_floor_prior_upper(cfg.prior)
    upper = _brm_data_value(source)
    upper isa Real || return (;)
    statement = "$(cfg.spelling) ~ $(cfg.prior)"
    _brm_check_hsgp_floor_below(floor, upper, statement, geometry, remedy;
                                prefix="sbimpl")
    (; floor_upper=(; upper, statement, source))
end

# A raw HSGP axis as Float64; rows outside a `rows=` mask may be `missing`.
_sb_hsgp_axis_values(name, raw, ::Nothing) =
    collect(Float64, _sb_real_vec(:hsgp, name, raw))
_sb_hsgp_axis_values(name, raw, mask::AbstractVector{Bool}) =
    _brm_axis_values(raw, mask, "sbimpl: `hsgp($name)`")

# The `rows=` mask of an HSGP term as a Bool vector over its `n` rows.
function _sb_hsgp_mask(options, n::Int)
    isnothing(options.rows) && return nothing
    source, raw = _sb_inner_data(:hsgp, options.rows)
    _brm_hsgp_row_mask(raw, n, source)
end

function _sb_hsgp_raw_axes(args)
    inners = Tuple(_sb_named_inner(:hsgp, a) for a in args)
    names = Tuple(name(i) for i in inners)
    backings = Tuple(parent(i) for i in inners)
    raw = map(backings) do backing
        backing isa DataColumn ? parent(backing) : nothing
    end
    names, backings, raw
end

_sb_hsgp_check_explicit_domain(fits, axes) =
    _brm_check_hsgp_domain(fits, axes; prefix="sbimpl")

function _sb_hsgp_at(kw, n::Int)
    haskey(kw, :at) || return nothing
    source, raw = _sb_inner_data(:hsgp, kw.at)
    raw isa AbstractVector{<:Integer} && !(eltype(raw) <: Bool) || error(
        "sbimpl: `hsgp(...; at=$source)` needs an integer position column")
    all(i -> 1 <= i <= n, raw) || error(
        "sbimpl: `hsgp(...; at=$source)` positions must lie in 1:$n")
    source
end

function _sb_hsgp_multiply(kw, n::Int)
    haskey(kw, :multiply) || return nothing
    source, raw = _sb_inner_data(:hsgp, kw.multiply)
    raw isa AbstractVector{<:Real} && length(raw) == n && all(isfinite, raw) || error(
        "sbimpl: `hsgp(...; multiply=$source)` needs $n finite numeric values")
    source
end

function _sb_hsgp_gather!(stmts, field::Symbol, at, multiply)
    result = field
    if at !== nothing
        result = Symbol(field, :_at)
        push!(stmts, Expr(:(=), result, Expr(:ref, field, at)))
    end
    if multiply !== nothing
        scaled = Symbol(field, :_multiplied)
        push!(stmts, Expr(:(=), scaled, Expr(:call, :.*, result, multiply)))
        result = scaled
    end
    result
end

_sb_predictor_term!(stmts, data, ::typeof(hsgp), t; group_block_lookup=Dict(),
                    term_overrides=Dict{Symbol,Any}(), target=nothing,
                    term_scope::Symbol=:population, kwargs...) = begin
    args = getargs(t); kw = getkwargs(t)
    # Hyper-predictor plans for this term (B1 validated them; each branch
    # below lowers or loudly refuses its shape). A plan can never silently
    # drop to shared sampled hyperparameters: every branch checks.
    if isnothing(target) && !isempty(_sb_hyper_plans(data))
        error("sbimpl: internal error — hyper-predictor plans need the " *
              "owning linear predictor (`target=nothing`)")
    end
    hyper_plans = _sb_hyper_plans_for(data, target, _brm_prepared_term_key(t))
    _check_term_kwargs(hsgp, kw)
    haskey(kw, :periodic) &&
        return _sb_hsgp_space_periodic_term!(
            stmts, data, t, term_overrides, target; scope=term_scope)
    isempty(args) && error("sbimpl: `hsgp(x...)` expects at least one positional axis")
    names, backings, raw = _sb_hsgp_raw_axes(args)
    raw_flags = map(x -> !isnothing(x), raw)
    (all(raw_flags) || all(!, raw_flags)) || error(
        "sbimpl: `hsgp(...)` cannot mix raw-data and model-derived axes")
    is_raw = all(raw_flags)
    n_axes = length(args)
    K, c = _brm_hsgp_options(kw, n_axes)
    cov = _brm_gp_cov(kw, :hsgp)
    # A kernel chosen by data (`cov = cov_by(…)`, decision 0a7g2lw): `cov` is
    # the selected one, and every code emits the same Stan program.
    choice = _brm_hsgp_kernel_choice(kw)
    cyclic = _brm_hsgp_cyclic(choice)
    cyclic && !isempty(hyper_plans) && error(
        "sbimpl: `hsgp(...; cov = cov_by(…))` lists `:periodic`, whose term takes " *
        "no hyper-predictors")
    period = _brm_gp_period(kw, :hsgp, cov)
    options = _brm_hsgp_extended_options(kw, n_axes, cov; latent=!is_raw)
    cov === :periodic && !cyclic && return _sb_hsgp_periodic_term!(
        stmts, data, t, names, raw, is_raw, K, kw, period, term_overrides,
        target, options; scope=term_scope)
    axes_suffix = join(string.(names), "_")
    # A grouped term's carrier is `hsgp_<axes>_by_<g>`, named and recorded in
    # its `by=` branch below; this ungrouped name is never bound for it, so it
    # records nothing (a second record would count as a second occurrence).
    suffix, col_name = _sb_unique_structured_term_names(
        stmts, :hsgp, axes_suffix, target;
        data=haskey(kw, :by) ? nothing : data, term=t, scope=term_scope)
    centeredness = _brm_hsgp_centeredness(kw, prod(K))
    partial = any(!iszero, centeredness)
    domain_fits = _brm_hsgp_domain_fits(kw, n_axes; required=!is_raw)
    orthogonal_to = _brm_hsgp_orthogonal_to(kw, n_axes)
    !is_raw && partial && error(
        "sbimpl: partial centering currently requires a raw-data HSGP axis")
    partial && cov !== :exp_quad && error(
        "sbimpl: partial centering (`centeredness=`) currently supports the " *
        "squared-exponential HSGP spectrum, not `cov=$(repr(cov))`")
    iso = _brm_gp_iso(kw, :hsgp)

    if !is_raw
        isempty(hyper_plans) || error(
            "sbimpl: hyper-predictors on a model-derived `hsgp(...)` axis " *
            "are not supported")
        n_axes == 1 || error(
            "sbimpl: model-derived `hsgp(...)` currently supports exactly one axis")
        iso || error(
            "sbimpl: one-dimensional model-derived `hsgp(...)` requires `iso=true`")
        haskey(kw, :by) && error(
            "sbimpl: model-derived `hsgp(...; by=...)` is not supported; " *
            "use an ungrouped population HSGP residual")
        all(b -> b isa ExprColumn, backings) || error(
            "sbimpl: model-derived `hsgp($(only(names)))` expects a sampled " *
            "linear predictor or assignment, got $(typeof(only(backings)))")

        x_name = only(names)
        center, L = only(domain_fits)
        # The spectral frequencies depend only on the fixed approximation
        # domain. Evaluate them with a one-row dummy axis; PHI itself is rebuilt
        # from the live sampled x inside `_sb_hsgp_latent*`.
        basis = _brm_hsgp_basis_state(
            ([center],), K, cov, iso, period; fits=domain_fits)
        omega2 = basis.omega2
        omega2_name = Symbol(:omega2_hsgp_, suffix)
        data[omega2_name] = omega2
        _sb_record_static!(data, omega2_name)
        rho_lower = basis.rho_lower
        _sb_hsgp_floor_check(term_overrides, t, rho_lower,
            _brm_hsgp_floor_geometry(K, c, domain_fits, true),
            _brm_hsgp_floor_remedy(true))
        # A data-chosen kernel's floor, or one of a `k` read from data, is a
        # datum, so the program is every code's and every `k`'s.
        if choice !== nothing || _brm_hsgp_data_k(kw)
            rho_lower_name = Symbol(:rho_lower_hsgp_, suffix)
            data[rho_lower_name] = rho_lower
            _sb_record_static!(data, rho_lower_name)
            rho_lower = rho_lower_name
        end
        submodel = _sb_gp_submodel_expr(_sb_hsgp_spectrum_submodel(
            _sb_hsgp_latent_submodel(orthogonal_to), cov, choice), term_overrides, t)
        push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
            submodel, term_overrides, t; data, stem=col_name, x=x_name, omega2=omega2_name, center, L, rho_lower,
            _sb_hsgp_spectrum_inputs!(data, cov, Symbol(:nu_hsgp_, suffix); choice,
                kernel_key=Symbol(:kernel_hsgp_, suffix))...)))
        return col_name
    end

    mask = _sb_hsgp_mask(options, length(first(raw)))
    axes = ntuple(n_axes) do j
        v = _sb_hsgp_axis_values(names[j], raw[j], mask)
        # A basis with an explicit domain needs no data (decision 1fk9b29).
        isempty(v) && isnothing(domain_fits) && error(
            "sbimpl: `hsgp($(names[j]))` cannot use an empty axis; an HSGP " *
            "over an axis that can be empty needs an explicit " *
            "`domain=(lower, upper)` (or `cov=:periodic`)")
        all(isfinite, v) || error(
            "sbimpl: `hsgp($(names[j]))` requires finite values")
        v
    end
    n = length(first(axes))
    all(v -> length(v) == n, axes) || error(
        "sbimpl: `hsgp(x...)` axes must have equal lengths (got $(length.(axes)))")
    projection_groups = _brm_hsgp_projection_groups(kw, n)
    at = _sb_hsgp_at(kw, n)
    multiply = _sb_hsgp_multiply(kw, isnothing(at) ? n : length(data[at]))

    if haskey(kw, :by)
        (at === nothing && multiply === nothing) || error(
            "sbimpl: `hsgp(...; at=.../multiply=...)` with `by=` is not supported")
        partial && error(
            "sbimpl: partial centering is an ungrouped HSGP weight geometry " *
            "and cannot be combined with `by=`")
        block_info = _sb_find_group_block(hsgp, t, group_block_lookup)
        isnothing(block_info) && error(
            "sbimpl: `hsgp($axes_suffix, by=...)` found no allocated per-group weight ",
            "block — prepass 2.5 should have allocated it")
        info = block_info
        gname = name(_sb_resolve_group_col((; kwarg=:by), t, data))
        # New levels (`cv_groups`, which `resample_groups` re-emits with) draw
        # fresh standardized weights from the block's own prior; the two
        # per-level constructions below have no value for a level the fit did
        # not see.
        if info.resampled
            haskey(kw, :cor) && error(
                "sbimpl: `resample_groups` / `cv_groups` names `$gname`, whose levels " *
                "`hsgp($axes_suffix; by=$gname, cor=...)` correlates: the correlation " *
                "covers the fitted levels only, and new levels of a level-correlated " *
                "grouping are not implemented")
            isnothing(orthogonal_to) || error(
                "sbimpl: `resample_groups` / `cv_groups` names `$gname`, and " *
                "`hsgp($axes_suffix; by=$gname, orthogonal_to=$(repr(orthogonal_to)))` " *
                "projects each level's curve with a fit on that level's training " *
                "rows; a new level has none, so its projection is undefined")
        end
        # A repeat over the same axes and group on another predictor takes
        # `hsgp_<target>_<axes>_by_<g>`, like the ungrouped carrier.
        suffix, col_name = _sb_unique_structured_term_names(
            stmts, :hsgp, axes_suffix, target; tail="_by_$gname", data, term=t,
            scope=term_scope)
        PHI_name = Symbol(:PHI_hsgp_, suffix, :_by_, gname)
        omega2_name = Symbol(:omega2_hsgp_, suffix, :_by_, gname)
        rho_lower_name = Symbol(:rho_lower_hsgp_, suffix, :_by_, gname)
        fitted = _sb_hsgp_fit_for_emission(
            data, PHI_name, names, axes, K, c, iso,
            domain_fits, orthogonal_to, options, mask)
        fits = fitted.fits
        # `orthogonal_to=` projects each level's rows with that level's fit.
        level_index = isnothing(orthogonal_to) ? nothing :
            (; idx_key=info.idx_name, n_key=Symbol(:n_, gname))
        basis = _brm_hsgp_basis_state(
            fitted.axes, K, cov, iso, period; fits, orthogonal=orthogonal_to,
            options.anchor, mask, fitted.projection,
            group=_sb_hsgp_projection_group(data, level_index))
        PHI, omega2 = basis.PHI, basis.omega2
        data[PHI_name] = PHI
        data[omega2_name] = omega2
        data[rho_lower_name] = basis.rho_lower
        floor_const = _sb_hsgp_floor_check(term_overrides, t, basis.rho_lower,
            _brm_hsgp_floor_geometry(K, c, fits, !isnothing(domain_fits)),
            _brm_hsgp_floor_remedy(!isnothing(domain_fits)))
        preproc_const = (; fits, K, c, iso, domain_fits, orthogonal_to,
             omega2_key=omega2_name, rho_lower_key=rho_lower_name,
             _sb_hsgp_option_const(options, fitted.support)..., floor_const...,
             _sb_hsgp_spectrum_const(cov, choice)...)
        isnothing(basis.projection) ||
            (preproc_const = merge(preproc_const, (; basis.projection, level_index)))
        _sb_record_preproc!(data, PHI_name, PreprocEntry(:hsgp, preproc_const,
            names, false))
        rho_plan = _sb_hyper_plan_for(hyper_plans, :length_scale)
        sigma_plan = _sb_hyper_plan_for(hyper_plans, :sd)
        level_cor = get(kw, :cor, nothing)
        # `cor=` correlates the levels of `by` (src/level_correlation.jl).
        lc = nothing
        if !isnothing(level_cor)
            what = "hsgp($axes_suffix; by=$gname, cor=$(_brm_level_cor_label(level_cor)))"
            lc = _brm_level_correlation(level_cor; what, prefix="sbimpl")
            _brm_check_level_correlation(lc, data[Symbol(:n_, gname)];
                                         what, group=gname, prefix="sbimpl")
            _brm_check_hyper_level_correlation(lc, hyper_plans; what, prefix="sbimpl")
        end
        level_arguments = _sb_hsgp_level_arguments!(data, lc, col_name)
        spectrum_inputs = _sb_hsgp_spectrum_inputs!(
            data, cov, Symbol(:nu_hsgp_, suffix, :_by_, gname); choice,
            kernel_key=Symbol(:kernel_hsgp_, suffix, :_by_, gname))
        if isnothing(rho_plan) && isnothing(sigma_plan)
            submodel = _sb_gp_submodel_expr(
                _sb_hsgp_spectrum_submodel(_sb_hsgp_level_submodel(lc, iso), cov, choice),
                term_overrides, t)
            push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
                submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name, omega2=omega2_name,
                rho_lower=rho_lower_name, beta=info.block_name, group_idx=info.idx_name,
                level_arguments..., spectrum_inputs...)))
        else
            iso || error("sbimpl: internal error — hyper-predictor reached " *
                         "aniso grouped emission (B1 should have refused it)")
            # Level count from prepass 2.5: the data scalar `n_<g>`, or the
            # weights' cv-sized local, so a new level's hyper effects are
            # re-drawn with its weights.
            G_name = info.n_levels
            info.resampled || haskey(data, G_name) || error(
                "sbimpl: internal error — hyper-predictor needs `$G_name`, " *
                "which prepass 2.5 should have stashed")
            hyper_inputs = _sb_hyper_inputs!(data, hyper_plans, col_name, gname, info.idx_name)
            # A predictor made entirely from slope vectors already has
            # one entry per level. G sizes a broadcast scalar or a ranef.
            count_input = any(p -> isnothing(p) || isempty(p.slopes) || !isempty(p.ranefs),
                (rho_plan, sigma_plan)) ? (; G=G_name) : (;)
            submodel = _sb_hsgp_by_hyper_model(
                term_overrides, t, rho_plan, sigma_plan, lc;
                matern=choice === nothing && _brm_hsgp_matern(cov),
                kernel=choice !== nothing)
            push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
                submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name, omega2=omega2_name,
                rho_lower=rho_lower_name, beta=info.block_name,
                group_idx=info.idx_name, count_input..., hyper_priors=hyper_plans,
                hyper_inputs..., level_arguments...,
                spectrum_inputs...)))
        end
        return col_name
    end

    PHI_name = Symbol(:PHI_hsgp_, suffix)
    omega2_name = Symbol(:omega2_hsgp_, suffix)
    rho_lower_name = Symbol(:rho_lower_hsgp_, suffix)
    centeredness_name = Symbol(:centeredness_hsgp_, suffix)
    spectrum_inputs() = _sb_hsgp_spectrum_inputs!(data, cov, Symbol(:nu_hsgp_, suffix);
        choice, kernel_key=Symbol(:kernel_hsgp_, suffix))
    if cyclic && cov === :periodic
        # A data-chosen kernel that selects the periodic one: its cosine and
        # sine columns, with their harmonic indices as the one column of
        # `omega2`, in the program every code of the term emits (`_sb_hsgp_kernel`).
        K1 = only(K)
        _sb_hsgp_periodic_frozen_check(data, PHI_name, names, K1, period, options)
        basis = _brm_hsgp_basis_state(
            (only(axes),), (K1,), :periodic, true, period; options.anchor, mask)
        data[PHI_name] = basis.PHI
        data[omega2_name] = reshape(basis.harmonics, :, 1)
        data[rho_lower_name] = basis.rho_lower
        floor_const = _sb_hsgp_floor_check(term_overrides, t, basis.rho_lower,
            _brm_hsgp_periodic_floor_geometry(K1, period),
            _BRM_HSGP_PERIODIC_FLOOR_REMEDY)
        _sb_record_preproc!(data, PHI_name, PreprocEntry(:hsgp,
            (; period, K=K1, iso=true, omega2_key=omega2_name,
             rho_lower_key=rho_lower_name, _sb_hsgp_option_const(options, nothing)...,
             floor_const..., _sb_hsgp_spectrum_const(cov, choice)...),
            names, false))
        submodel = _sb_gp_submodel_expr(:_sb_hsgp_kernel, term_overrides, t)
        push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
            submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name,
            omega2=omega2_name, rho_lower=rho_lower_name, spectrum_inputs()...)))
        return _sb_hsgp_gather!(stmts, col_name, at, multiply)
    end
    fitted = _sb_hsgp_fit_for_emission(
        data, PHI_name, names, axes, K, c, iso,
        domain_fits, orthogonal_to, options, mask)
    fits = fitted.fits
    basis = _brm_hsgp_basis_state(
        fitted.axes, K, cov, iso, period; fits, orthogonal=orthogonal_to,
        options.anchor, mask, fitted.projection,
        projection_groups=map(g -> g.values, projection_groups))
    PHI, omega2 = basis.PHI, basis.omega2
    data[PHI_name] = PHI
    data[omega2_name] = omega2
    data[rho_lower_name] = basis.rho_lower
    partial && (data[centeredness_name] = centeredness)
    floor_const = _sb_hsgp_floor_check(term_overrides, t, basis.rho_lower,
        _brm_hsgp_floor_geometry(K, c, fits, !isnothing(domain_fits)),
        _brm_hsgp_floor_remedy(!isnothing(domain_fits)))
    preproc_const = (; fits, K, c, iso, domain_fits, orthogonal_to,
                     projection_sources=map(g -> g.source, projection_groups),
                     omega2_key=omega2_name, rho_lower_key=rho_lower_name,
                     _sb_hsgp_option_const(options, fitted.support)...,
                     floor_const..., _sb_hsgp_spectrum_const(cov, choice)...)
    partial && (preproc_const = merge(preproc_const, (; centeredness)))
    isnothing(basis.projection) ||
        (preproc_const = merge(preproc_const, (; basis.projection)))
    _sb_record_preproc!(data, PHI_name, PreprocEntry(
        :hsgp, preproc_const, names, false))
    submodel_name = if partial
        iso ? :_sb_hsgp_partial : :_sb_hsgp_partial_aniso
    else
        _sb_hsgp_spectrum_submodel(iso ? :_sb_hsgp : :_sb_hsgp_aniso, cov, choice)
    end
    rho_plan = _sb_hyper_plan_for(hyper_plans, :length_scale)
    sigma_plan = _sb_hyper_plan_for(hyper_plans, :sd)
    if isnothing(rho_plan) && isnothing(sigma_plan)
        submodel = _sb_gp_submodel_expr(submodel_name, term_overrides, t)
    else
        iso || error("sbimpl: internal error — hyper-predictor reached " *
                     "aniso ungrouped emission (B1 should have refused it)")
        submodel = _sb_gp_hyper_submodel_expr(
            submodel_name, term_overrides, t, rho_plan, sigma_plan)
    end
    call = partial ? _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name, omega2=omega2_name,
        rho_lower=rho_lower_name, centeredness=centeredness_name) :
        _sb_term_model_call(submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name,
                            omega2=omega2_name, rho_lower=rho_lower_name,
                            spectrum_inputs()...)
    push!(stmts, Expr(:call, :~, col_name, call))
    _sb_hsgp_gather!(stmts, col_name, at, multiply)
end

# A fixed spatial box and an observation-row periodic axis. The basis keys
# remain separate so Stan receives O(locations × spatial modes + observations
# × Fourier modes) data, not the full tensor basis on observations.
function _sb_hsgp_space_periodic_term!(stmts, data, t, term_overrides, target;
                                       scope::Symbol=:population)
    kw = getkwargs(t)
    args = getargs(t)
    haskey(kw, :k) || error(
        "sbimpl: spatial × periodic HSGP needs `k=` for each axis")
    names, _, raw = _sb_hsgp_raw_axes(args)
    length(names) >= 2 || error("sbimpl: `periodic=` needs spatial and periodic axes")
    last(names) === kw.periodic || error(
        "sbimpl: `periodic=` must name the last raw-data axis")
    all(!isnothing, raw) || error(
        "sbimpl: spatial × periodic HSGP axes must be raw data")
    for key in (:by, :cor, :rows, :anchor, :extrapolate, :multiply)
        haskey(kw, key) && error(
            "sbimpl: spatial × periodic HSGP does not accept `$key=`")
    end
    _brm_gp_iso(kw, :hsgp) || error(
        "sbimpl: spatial × periodic HSGP currently shares one spatial length scale; " *
        "use `iso=true`")
    isempty(_sb_hyper_plans_for(data, target, _brm_prepared_term_key(t))) || error(
        "sbimpl: spatial × periodic HSGP does not accept hyper-predictors")
    for key in (:length_scale, :sd)
        isnothing(_sb_term_cfg(term_overrides, t, key)) || error(
            "sbimpl: spatial × periodic HSGP does not yet accept an explicit `$key` prior")
    end
    K, _ = _brm_hsgp_options(kw, length(names))
    n_space_axes = length(names) - 1
    fits = _brm_hsgp_domain_fits(kw, n_space_axes; required=true)
    orthogonal = _brm_hsgp_orthogonal_to(kw, n_space_axes)
    _brm_hsgp_check_group_projection(orthogonal, kw; space_periodic=true)
    orthogonal === :linear && error(
        "sbimpl: spatial × periodic HSGP supports `orthogonal_to=:intercept`")
    period = _brm_gp_period(kw, :hsgp, :periodic)
    axes = Tuple(_sb_hsgp_axis_values(names[j], raw[j], nothing)
        for j in 1:n_space_axes)
    n_locations = length(first(axes))
    all(x -> length(x) == n_locations, axes) || error(
        "sbimpl: spatial HSGP axes must have equal lengths")
    time = _sb_hsgp_axis_values(last(names), last(raw), nothing)
    at = _sb_hsgp_at(kw, n_locations)
    at === nothing && error("sbimpl: spatial × periodic HSGP needs `at=`")
    data[at] = last(_sb_inner_data(:hsgp, kw.at))
    length(data[at]) == length(time) || error(
        "sbimpl: `at=` and the periodic axis must have equal row counts")
    _brm_check_hsgp_domain(fits, axes; prefix="sbimpl")
    space = _brm_hsgp_basis_state(axes, K[1:end-1], :exp_quad, true,
        nothing; fits, orthogonal)
    periodic = _brm_hsgp_basis_state((time,), (last(K),), :periodic,
        true, period)
    suffix, col_name = _sb_unique_structured_term_names(
        stmts, :hsgp, join(string.(names), "_"), target;
        data, term=t, scope)
    keys = (; PHI_space=Symbol(:PHI_space_hsgp_, suffix),
        omega2_space=Symbol(:omega2_space_hsgp_, suffix),
        PHI_period=Symbol(:PHI_period_hsgp_, suffix),
        harmonics=Symbol(:harmonics_hsgp_, suffix),
        rho_lower=Symbol(:rho_lower_hsgp_, suffix))
    data[keys.PHI_space] = space.PHI
    data[keys.omega2_space] = space.omega2
    data[keys.PHI_period] = periodic.PHI
    data[keys.harmonics] = periodic.harmonics
    data[keys.rho_lower] = Float64[space.rho_lower, periodic.rho_lower]
    _sb_record_preproc!(data, keys.PHI_space, PreprocEntry(
        :space_periodic_hsgp,
        (; K, fits, orthogonal, projection=space.projection, period,
         setting_fields=_brm_setting_fields(
            kw, (:k, :domain, :period)), keys, at), names, false))
    call = _sb_term_model_call(:_sb_hsgp_space_periodic, term_overrides, t;
        data, stem=col_name, keys..., at)
    push!(stmts, Expr(:call, :~, col_name, call))
    col_name
end

# `hsgp(x; cov=:periodic, period=...)`: one raw axis, `2k` cosine/sine
# columns, harmonic indices and the periodic validity floor as data. The
# periodic basis has no boundary factor, domain or projection, and its grouped
# spelling is not implemented, so every such keyword is refused by name rather
# than silently ignored.
function _sb_hsgp_periodic_term!(stmts, data, t, names, raw, is_raw, K, kw,
                                 period, term_overrides, target=nothing,
                                 options=_brm_hsgp_extended_options(kw, length(names), :periodic);
                                 scope::Symbol=:population)
    n_axes = length(names)
    n_axes == 1 || error(
        "sbimpl: `hsgp(...; cov=:periodic)` supports exactly one axis, got $n_axes")
    is_raw || error(
        "sbimpl: `hsgp(...; cov=:periodic)` currently requires a raw-data axis; " *
        "a model-derived periodic axis is not supported")
    _brm_gp_iso(kw, :hsgp) || error(
        "sbimpl: `hsgp(...; cov=:periodic)` has one axis and one length scale; " *
        "`iso=false` has no meaning here")
    any(!iszero, _brm_hsgp_centeredness(kw, 2 * only(K))) && error(
        "sbimpl: partial centering currently supports the exp_quad HSGP spectrum")
    for key in (:c, :domain, :orthogonal_to, :by)
        haskey(kw, key) && error(
            "sbimpl: `hsgp(...; cov=:periodic)` does not accept `$key=`: the " *
            "periodic cosine/sine basis has no boundary factor and needs no " *
            "domain, and its grouped/projected spellings are not implemented")
    end
    K1 = only(K)
    x = only(names)
    # The periodic basis needs no data, so an empty axis is admitted: the term
    # keeps its parameters, prior-only (decision 1fk9b29).
    mask = _sb_hsgp_mask(options, length(only(raw)))
    axis = _sb_hsgp_axis_values(x, only(raw), mask)
    all(isfinite, axis) || error("sbimpl: `hsgp($x)` requires finite values")
    at = _sb_hsgp_at(kw, length(axis))
    multiply = _sb_hsgp_multiply(kw,
        isnothing(at) ? length(axis) : length(data[at]))

    # Carrier disambiguation follows the mainline `hsgp` path: the first
    # `hsgp(x; cov=:periodic)` keeps `hsgp_<x>`; a repeat over the same axis
    # takes `hsgp_<target>_<x>` (snag periodic-hsgp-sh-2b41252b).
    suffix, col_name = _sb_unique_structured_term_names(
        stmts, :hsgp, string(x), target; data, term=t, scope)
    PHI_name = Symbol(:PHI_hsgp_, suffix)
    harmonics_name = Symbol(:harmonics_hsgp_, suffix)
    rho_lower_name = Symbol(:rho_lower_hsgp_, suffix)
    _sb_hsgp_periodic_frozen_check(data, PHI_name, names, K1, period, options)
    basis = _brm_hsgp_basis_state(
        (axis,), (K1,), :periodic, true, period; options.anchor, mask)
    data[PHI_name] = basis.PHI
    data[harmonics_name] = basis.harmonics
    data[rho_lower_name] = basis.rho_lower
    # The periodic floor is fixed, but replay may supply a new data upper bound.
    floor_const = _sb_hsgp_floor_check(term_overrides, t, basis.rho_lower,
        _brm_hsgp_periodic_floor_geometry(K1, period),
        _BRM_HSGP_PERIODIC_FLOOR_REMEDY)
    _sb_record_preproc!(data, PHI_name, PreprocEntry(:hsgp,
        (; cov=:periodic, period, K=K1, iso=true,
         harmonics_key=harmonics_name, rho_lower_key=rho_lower_name,
         _sb_hsgp_option_const(options, nothing)..., floor_const...),
        names, false))
    submodel = _sb_gp_submodel_expr(:_sb_hsgp_periodic, term_overrides, t)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, PHI=PHI_name,
        harmonics=harmonics_name, rho_lower=rho_lower_name)))
    _sb_hsgp_gather!(stmts, col_name, at, multiply)
end

_brm_hsgp_axes_suffix(t) =
    join((string(name(_sb_named_inner(:hsgp, a))) for a in getargs(t)), "_")
_sb_hsgp_group_field(call) = (; name=Symbol(:hsgpw_, _brm_hsgp_axes_suffix(call)), group=(; kwarg=:by))

function _sb_term_group_block(::typeof(hsgp), call)
    kw = getkwargs(call)
    haskey(kw, :by) || return nothing
    _check_term_kwargs(hsgp, kw)
    _brm_gp_cov(kw, :hsgp) === :periodic && error(
        "sbimpl: `hsgp(...; cov=:periodic)` does not accept `by=`: the " *
        "grouped periodic basis is not implemented")
    args = getargs(call)
    isempty(args) && error("sbimpl: `hsgp(x...; by=...)` expects at least one positional axis")
    (; name, group) = _sb_hsgp_group_field(call)
    K, _ = _brm_hsgp_options(kw, length(args))
    field = (; name, n_per_group=prod(K), group, prior=:iid_normal)
    # `cor = multigroup(coordinates, lambda; k)` draws its standardized weights
    # on the `k^D` inducing grid instead of per level (src/level_correlation.jl).
    cor = get(kw, :cor, nothing)
    _brm_multigroup_coordinates_form(cor) &&
        (field = merge(field, (; n_rows=_brm_multigroup_grid_size(cor))))
    (; fields=[field])
end

# An `ar`/`dar` path, an exact `gp` and an `me` covariate have one latent value
# per fitted row, in row order. So the draws of the fit belong to the values the
# term read there, which this record keeps for `reprocess` to compare: the
# program itself places a latent value by its row alone. An `interval_censored`
# covariate has one per censored row, so its record is the limit of each such row.
# A frozen re-emission on other rows (a rebuilt plan) is held to the fit's.
function _sb_record_latent_rows!(data, term::Symbol, sources::Tuple, columns::Tuple)
    key = Symbol(:__sb_latent_rows__, term, :_, join(sources, "_"))
    frozen = _sb_frozen_preproc_entry(data, key, :latent_rows, sources)
    isnothing(frozen) || _sb_check_latent_rows(frozen, columns)
    _sb_record_preproc!(data, key, something(frozen,
        PreprocEntry(:latent_rows, (; term, columns=map(copy, columns)), sources, true)))
end

# A frozen replay evaluates the fitted latent values, so its rows must be the
# fitted ones from the first on: the leading part of a path is that path, and of
# a Gaussian process that process (its Cholesky factor is lower triangular).
function _sb_check_latent_rows(e::PreprocEntry, columns::Tuple)
    term = e.const_.term
    spelled = term === :interval_censored ?
        "`interval_censored($(e.raw_ref[1]); upper=$(e.raw_ref[2]))`" :
        "`$term($(join(e.raw_ref, ", ")))`"
    all(raw -> raw isa AbstractVector, columns) || error(
        "sbimpl: reprocess: the columns of $spelled must be vectors")
    all(zip(columns, e.const_.columns)) do (raw, fitted)
        n = length(raw)
        n <= length(fitted) && all(i -> isequal(raw[i], fitted[i]), 1:n)
    end && return nothing
    reason = if term in (:ar, :dar)
        "holds one latent value per fitted time, in the order of the fitted rows, " *
        "and the new data has other times. Its path does not carry to them, and a " *
        "forecast of it is not supported. Keep the fitted times"
    elseif term === :interval_censored
        "holds one hidden value per censored row of the fit, between the limits of " *
        "that row, and the new data has other censored rows or limits. Draws of the " *
        "fit cannot predict them. Keep the fitted rows"
    else
        "holds one latent value per fitted row, in the order of the fitted rows, and " *
        "the new data has other values of $(join(string.("`", e.raw_ref, "`"), ", ")). " *
        "Its latent values do not carry to them. Keep the fitted rows"
    end
    error("sbimpl: reprocess: $spelled $reason (or the first of them, in their order), ",
        "or use `freeze_constants=false` to rebuild the term for a new fit.")
end
function _sb_replay_latent_columns(e::PreprocEntry, df)
    columns = map(source -> _brm_df_column(df, source), e.raw_ref)
    e.const_.term === :interval_censored || return columns
    (_sb_censoring_limits(e.raw_ref, columns...),)
end

# A censored row holds its limit, a measured row holds nothing. Compare in
# Float64 just as _sb_interval_censored_predictor_plan does when it sets Jinterval.
function _sb_censoring_limits(sources, x, upper)
    _sb_real_vec(:interval_censored, sources[1], x)
    _sb_real_vec(:interval_censored, sources[2], upper)
    length(x) == length(upper) || error(
        "sbimpl: reprocess: `$(sources[1])` and `$(sources[2])` must be vectors of one length")
    limits = Vector{Union{Nothing,Float64}}(nothing, length(x))
    for (i, (value, bound)) in enumerate(zip(x, upper))
        limit = Float64(bound)
        Float64(value) == limit && (limits[i] = limit)
    end
    limits
end

# `ar(time; p=1)` AR(1) residual submodel. Routes to `_sb_ar1`, which owns the
# phi / epsilon parameters and returns the per-row u[t] as a single length-N
# column. popefs multiplies by an overall beta -- harmless, but a direct-
# summand variant would skip it.
_sb_predictor_term!(stmts, data, ::typeof(ar), t; target=nothing, kwargs...) = begin
    xname, raw = _sb_inner_data(:ar, only(getargs(t)))
    prepared = _brm_prepare_term(t, something(target, :__sb_term__),
        (; data=Dict{Symbol,Any}(xname => raw)))
    # Ensure the time column lands in `data`. The prepass already handles this
    # for named data columns, but be defensive -- the submodel uses it as a
    # length probe via `num_elements(time)`.
    data[xname] = prepared.state.time
    _sb_record_latent_rows!(data, :ar, (xname,), (prepared.state.time,))
    # Namespace the AR(1) column (and thus the `_sb_ar1` phi/epsilon parameters it
    # owns) by the RESPONSE, not just the time column: two `ar(time; p=1)` terms
    # over the SAME time axis on different responses (e.g. a shared-Rt model with
    # `log_ru ~ 1 + ar(t)` AND `logit_ihr ~ 1 + ar(t)`) would otherwise both emit
    # `ar_<t> ~ _sb_ar1(...)` and collide (`name ∉ keys(info)`).
    col_name = isnothing(target) ? Symbol(:ar_, xname) : Symbol(:ar_, target, :_, xname)
    push!(stmts, :($col_name ~ _sb_ar1(; time=$xname)))
    col_name
end

# `dar(time; p=1)` is the direct differenced-AR trajectory. Unlike `ar`, the
# term owns the whole model-scale contribution: its beta/sigma/z parameters
# produce a zero-start path that is added to the formula intercept without a
# second population coefficient.
_sb_predictor_term!(stmts, data, ::typeof(dar), t;
                    target::Symbol, term_overrides=Dict{Symbol,Any}(), kwargs...) = begin
    xname, raw = _sb_inner_data(:dar, only(getargs(t)))
    prepared = _brm_prepare_term(t, target,
        (; data=Dict{Symbol,Any}(xname => raw)))
    data[xname] = prepared.state.time
    _sb_record_latent_rows!(data, :dar, (xname,), (prepared.state.time,))
    col_name = Symbol(:dar_, target, :_, xname)
    submodel = _sb_dar_submodel_expr(term_overrides, t)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, time=xname)))
    col_name
end
# `rw(time)` is the pure random-walk trajectory: `dar` without a persistence
# coefficient. It owns its innovation scale and its innovations (zero start) or
# standardized values (sum to zero); a zero-start walk's formula intercept is the
# initial level, a sum-to-zero walk's its mean level. A sum-to-zero walk also
# binds its `order`.
_sb_predictor_term!(stmts, data, ::typeof(rw), t;
                    target::Symbol, term_overrides=Dict{Symbol,Any}(), kwargs...) = begin
    xname, raw = _sb_inner_data(:rw, only(getargs(t)))
    prepared = _brm_prepare_term(t, target,
        (; data=Dict{Symbol,Any}(xname => raw)))
    st = prepared.state
    col_name = Symbol(:rw_, target, :_, xname)
    keys_ = (; n_steps=Symbol(col_name, :_n_steps), n_new_steps=Symbol(col_name, :_n_new_steps),
               time_idx=Symbol(col_name, :_time_idx),
               (st.sum_to_zero && st.order == 1 ? (; order=Symbol(col_name, :_order)) : (;))...)
    for key in values(keys_)
        haskey(data, key) && error("sbimpl: `rw` reserves data key `$key`, but that name is already used")
    end
    data[keys_.n_steps] = st.n_steps
    data[keys_.n_new_steps] = 0
    data[keys_.time_idx] = st.time_idx
    haskey(keys_, :order) && (data[keys_.order] = st.order)
    # replay: a forecast appends steps past the fitted grid; recorded on the index key
    _sb_record_preproc!(data, keys_.time_idx, PreprocEntry(:rw, (; steps=st.steps, keys=keys_), xname, true))
    submodel = _sb_rw_submodel_expr(term_overrides, t)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, keys_...)))
    col_name
end
# `cdar(step; by=group, cor=C)`: the grouped correlated damped walk. The shared
# preparation resolves the step grid, the group levels, the index maps and the
# Cholesky factor; they ride as data under the term's own name. Independent
# levels (no `cor=`, or `cor=I`) have no factor: `_sb_cdar_iid` and no
# `L` / `A_new` / `L_new` keys.
_sb_predictor_term!(stmts, data, ::typeof(cdar), t;
                    target::Symbol, term_overrides=Dict{Symbol,Any}(), kwargs...) = begin
    args, kw = getargs(t), getkwargs(t)
    length(args) == 1 || error("sbimpl: `cdar(step; by=group, cor=C)` needs exactly one step axis")
    haskey(kw, :by) || error("sbimpl: `cdar(step; by=group, cor=C)` needs `by=`")
    xname, raw = _sb_inner_data(:cdar, only(args))
    gname, graw = _sb_inner_data(:cdar, kw.by)
    ctx = Dict{Symbol,Any}(xname => raw, gname => graw)
    cname = nothing
    if haskey(kw, :cor) && kw.cor isa NamedColumn
        cname, craw = _sb_inner_data(:cdar, kw.cor)
        ctx[cname] = craw
        if craw isa LinearAlgebra.UniformScaling
            # `cor = I`: independent levels, no matrix and no Stan data; a redraw
            # of unseen levels reads no `cor` either
            delete!(data, cname)
            cname = nothing
        else
            # the prepass stashed the raw matrix field; it is a fitted constant of this
            # term (its factor is frozen on replay), so it replays as one
            haskey(data, cname) && _sb_record_preproc!(data, cname,
                PreprocEntry(:static, craw, nothing, false))
        end
    end
    prepared = _brm_prepare_term(t, target, (; data=ctx))
    st = prepared.state
    col_name = Symbol(:cdar_, target, :_, xname)
    independent = isnothing(st.L)
    factor_keys = independent ? (;) :
        (; L=Symbol(col_name, :_L), A_new=Symbol(col_name, :_A_new),
           L_new=Symbol(col_name, :_L_new))
    keys_ = (; n_groups=Symbol(col_name, :_n_groups), n_steps=Symbol(col_name, :_n_steps),
               n_new_steps=Symbol(col_name, :_n_new_steps),
               n_new_groups=Symbol(col_name, :_n_new_groups), factor_keys...,
               group_idx=Symbol(col_name, :_group_idx), step_idx=Symbol(col_name, :_step_idx))
    for key in values(keys_)
        haskey(data, key) && error("sbimpl: `cdar` reserves data key `$key`, but that name is already used")
    end
    data[keys_.n_groups] = st.n_groups
    data[keys_.n_steps] = st.n_steps
    data[keys_.n_new_steps] = 0
    data[keys_.n_new_groups] = 0
    if !independent
        data[keys_.L] = st.L
        data[keys_.A_new] = zeros(0, st.n_groups)
        data[keys_.L_new] = zeros(0, 0)
    end
    data[keys_.group_idx] = st.group_idx
    data[keys_.step_idx] = st.step_idx
    # replay: the group levels and the factor are constants of the fitted term; a
    # forecast appends steps past the fitted grid, and a resample replay redraws the
    # levels its rows name, reading `cor` over the fitted and new levels from the
    # replay's `cor_key` field. Recorded on the step-index key; the other keys ride along.
    _sb_record_preproc!(data, keys_.step_idx, PreprocEntry(:cdar,
        (; steps=st.steps, groups=st.groups, L=st.L, keys=keys_, cor_key=cname),
        (xname, gname), true))
    submodel = _sb_cdar_submodel_expr(term_overrides, t; independent)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, keys_...)))
    col_name
end
# `car(area; edges=(from, to), type=...)`: the shared preparation builds the
# graph, its components and BYM2 scaling factors; they ride as data under the
# term's own name. `_sb_car_data!` writes them, so a fresh `reprocess` rebuild
# and the construction emit the same keys.
const _SB_CAR_GRAPH_FIELDS = (:nodes, :n_struct, :n_nodes, :node1, :node2,
    :comp_start, :comp_size, :struct_idx, :inv_scale, :island_idx, :n_island)
_sb_car_graph_record(st) =
    NamedTuple{_SB_CAR_GRAPH_FIELDS}(map(f -> getproperty(st, f), _SB_CAR_GRAPH_FIELDS))
function _sb_car_keys(col_name::Symbol, type::Symbol, scaled::Bool=type === :bym2)
    names = type === :bym2 ?
        (:n_struct, :n_nodes, :node1, :node2, :comp_start, :comp_size,
         :struct_idx, :inv_scale, :row_idx) :
        scaled ?
        (:n_struct, :n_island, :node1, :node2, :comp_start, :comp_size,
         :struct_idx, :island_idx, :inv_scale, :row_idx) :
        (:n_struct, :node1, :node2, :comp_start, :comp_size, :struct_idx, :row_idx)
    NamedTuple{names}(map(n -> Symbol(col_name, :_, n), names))
end
function _sb_car_data!(data, keys_, st)
    for (field, key) in pairs(keys_)
        data[key] = getproperty(st, field)
    end
    data
end
_sb_predictor_term!(stmts, data, ::typeof(car), t;
                    target::Symbol, term_overrides=Dict{Symbol,Any}(), kwargs...) = begin
    area, (from, to), nodes, type, scaled = _brm_car_arguments(t)
    aname, araw = _sb_inner_data(:car, area)
    fname, fraw = _sb_inner_data(:car, from)
    tname, traw = _sb_inner_data(:car, to)
    inner = Dict{Symbol,Any}(aname => araw, fname => fraw, tname => traw)
    # the replay record names the graph's columns: the area, both edge ends and,
    # when the term declares one, the `nodes=` vector
    raw_ref = (aname, fname, tname)
    if nodes !== nothing
        nname, nraw = _sb_inner_data(:car, nodes)
        inner[nname] = nraw
        raw_ref = (raw_ref..., nname)
    end
    prepared = _brm_prepare_term(t, target, (; data=inner))
    st = prepared.state
    col_name = Symbol(:car_, target, :_, aname)
    keys_ = _sb_car_keys(col_name, type, scaled)
    for key in values(keys_)
        haskey(data, key) && error("sbimpl: `car` reserves data key `$key`, but that name is already used")
    end
    _sb_car_data!(data, keys_, st)
    # replay: the graph is a constant of the fitted term (frozen), or rebuilt from
    # the new area, edge and node columns (fresh). Recorded on the row-index key;
    # the other keys ride along.
    graph = _sb_car_graph_record(st)
    _sb_record_preproc!(data, keys_.row_idx, PreprocEntry(:car,
        (; type, scaled, graph, keys=keys_), raw_ref, true))
    submodel = _sb_car_submodel_expr(term_overrides, t, type, scaled)
    push!(stmts, Expr(:call, :~, col_name, _sb_term_model_call(
        submodel, term_overrides, t; data, stem=col_name, keys_...)))
    col_name
end

# `fit(values)`, where RKBRMI resolves a formula's coefficient names here. On its
# frozen replay (`_brm_frozen_replay`) this is the fit the shared design reads
# under the same key, since the replay's rows can be too few or lack a level.
# Nothing is recorded, and a state without that fit reads the rows.
function _sb_named_fit(fit, tag::Symbol, source::Symbol, values, training)
    replay = _brm_frozen_replay()
    (isnothing(replay) || source in replay.resample) && return fit(values)
    isnothing(replay.fits) && return fit(training(replay.training))
    haskey(replay.fits, (tag, source)) ? replay.fits[(tag, source)] : fit(values)
end

# Vector-wise wrapper predictors: `zscale`, `standardize`, and `center`
# need the whole inner column to compute (mean / sd are not element-wise),
# so the generic broadcast-based fallback in `_sb_materialize_vec` won't
# do. Materialize the inner separately, apply the transform, stash. (The
# brms-style `protect(...)` no-op is handled by the generic fallback once
# `protect(x::Real) = x` is defined in macro.jl.)
for (fn, kind, fitf, applyf) in (
        (:zscale,      :zscale,      :_brm_fit_zscale, :_brm_apply_zscale),
        (:standardize, :standardize, :_brm_fit_zscale, :_brm_apply_zscale),
        (:center,      :center,      :_brm_fit_center, :_brm_apply_center),
    )
    # fit → apply keeps the construct-time column byte-identical to the old
    # one-pass while exposing the fitted constant `c` for the preproc record
    # (so `reprocess` can re-apply it, frozen, to a new df). `raw_ref` is the
    # inner column-node tree, re-materialised on the new df at reprocess time.
    # A frozen re-emission reuses the recorded constant instead of refitting.
    @eval function _sb_predictor_term!(stmts, data, ::typeof($fn), t; kwargs...)
        inner = _brm_transform_input(t; prefix="sbimpl")
        isnothing(inner) && error(
            "sbimpl: `$($(QuoteNode(fn)))(x)` takes exactly one argument")
        if _sb_term_refs_mi(inner)
            cn = _brm_wrapper_col_name($(QuoteNode(fn)), inner)
            _sb_claim_generated_name!(data, cn, $(QuoteNode(kind)), inner)
            return _sb_emit_mi_transform!(stmts, data,
                $(QuoteNode(Symbol(:missing_, kind))), inner, cn)
        end
        cn = _brm_wrapper_col_name($(QuoteNode(fn)), inner)
        _sb_claim_generated_name!(data, cn, $(QuoteNode(kind)), inner)
        frozen = _sb_frozen_preproc_entry(data, cn, $(QuoteNode(kind)), inner)
        v = _sb_term_rows(_sb_materialize_vec(inner), inner)
        c = isnothing(frozen) ? _sb_named_fit($fitf, $(QuoteNode(kind)), cn, v,
            training -> collect(Float64, _brm_replay_expression(inner, training))) :
            frozen.const_
        v_t = $applyf(c, v)
        data[cn] = v_t
        _sb_record_preproc!(data, cn, PreprocEntry($(QuoteNode(kind)), c, inner, false))
        cn
    end
end

# `standardize(x)[g]` / `x[g]` outside the population design (a random-effect
# slope): the shared indexed column (`_brm_population_column`), whose fit a
# frozen re-emission reuses. Other indexing shapes stay data expressions.
function _sb_predictor_term!(stmts, data, ::typeof(getindex), t; kwargs...)
    column = _sb_population_columns(data)(t)
    isnothing(column) && return _sb_materialize_protect_term!(stmts, data, getindex, t)
    _sb_shared_population_column!(data, only(column))
end

# Fallback: a "plain" expression like `log(exposure)` or `a^2` reaching this
# point is treated as an implicit `protect(...)` -- materialize the whole
# subtree to a Stan data vector and let popefs supply the beta. Errors out
# if any leaf isn't a raw data column (e.g. references a sampled parameter
# directly), preserving the old "unsupported" diagnostic.
function _sb_materialize_protect_term!(stmts, data, f, t)
    if _sb_term_refs_mi(t)
        cn = _brm_expression_col_name(t)
        _sb_claim_generated_name!(data, cn, :protect, t)
        _sb_mi_predictor_assignment!(stmts, cn, _sb_scalar_expr(t, data))
        return cn
    end
    values = try
        _sb_materialize_vec(t)
    catch err
        _ee = _as_error_exception(err); isnothing(_ee) && rethrow()
        error("sbimpl: unsupported predictor-term function `$f` (supported: `mo`, `mo1`, `me`, `interval_censored`, `s`, `ar`, `dar`, `rw`, `cdar`, `protect`, `zscale`, `center`, `standardize`, or any expression in raw data columns) -- materialization failed: $(_ee.msg)")
    end
    v = _sb_term_rows(values, t)
    cn = _brm_expression_col_name(t)
    _sb_claim_generated_name!(data, cn, :protect, t)
    data[cn] = v
    # Element-wise pure transform: no fitted constant, just re-materialise
    # the same expr tree against the new df (freeze-agnostic).
    _sb_record_preproc!(data, cn, PreprocEntry(:protect, nothing, t, false))
    cn
end
_sb_predictor_term!(stmts, data, f::Function, t; kwargs...) =
    _sb_materialize_protect_term!(stmts, data, f, t)

# Completed covariates and deterministic data/completion expressions are
# predictor values, not explicit coefficients. Follow assignment RHSs so a
# product cannot hide a sampled coefficient behind a completed-value alias.
# `seen` holds the declarations followed so far.
_sb_term_refs_param(t) = _sb_term_refs_param(t, _BRMVisitedDeclarations())
function _sb_term_refs_param(t::NamedColumn, seen)
    parent(t) isa DataColumn && return false
    _brm_first_visit!(seen, t) || return false
    !isnothing(_sb_mi_predictor_plan(t)) && return false
    rhs = _sb_mi_assignment_rhs(t)
    !isnothing(rhs) && return _sb_term_refs_param(rhs, seen)
    op = parent(t)
    if op isa ExprColumn && getf(op) === (~)
        lhs = first(getargs(op, 2))
        lhs isa NamedColumn && parent(lhs) isa DataColumn && return false
    end
    true
end
_sb_term_refs_param(t::ExprColumn, seen) =
    any(arg -> _sb_term_refs_param(arg, seen), getargs(t))
_sb_term_refs_param(_, _seen) = false

# A completed mi() column is a model value, while its observed training rows
# provide fixed transform constants. Keep those two uses separate: no fitted
# mean or SD may depend on a posterior imputation.
function _sb_mi_predictor_plan(x::NamedColumn)
    op = parent(x)
    if op isa ExprColumn && getf(op) === assign
        projection = last(getargs(op, 2))
        if projection isa ExprColumn && getf(projection) === brm_joint_column
            block, column = getargs(projection)[1:2]
            joint = first(getargs(parent(block), 2))
            raw_column = joint_response_columns(joint)[column]
            raw = parent(parent(raw_column))
            observed = findall(!ismissing, raw)
            return _BRMMissingResponsePlan(name(raw_column), collect(raw), observed,
                findall(ismissing, raw), Float64[raw[i] for i in observed])
        end
    end
    op isa ExprColumn && getf(op) === (~) || return nothing
    _brm_missing_response_plan(first(getargs(op, 2)); prefix="sbimpl")
end
# Named assignments retain their defining operation. Follow only its RHS:
# walking a sampling declaration's location would conflate the sampled value
# with a deterministic transform of its inputs.
function _sb_mi_assignment_rhs(x::NamedColumn)
    op = parent(x)
    op isa ExprColumn && getf(op) === assign ? last(getargs(op, 2)) : nothing
end
_sb_term_refs_mi(x) = _sb_term_refs_mi(x, _BRMVisitedDeclarations())
function _sb_term_refs_mi(x::NamedColumn, seen)
    _brm_first_visit!(seen, x) || return false
    !isnothing(_sb_mi_predictor_plan(x)) && return true
    rhs = _sb_mi_assignment_rhs(x)
    !isnothing(rhs) && _sb_term_refs_mi(rhs, seen)
end
_sb_term_refs_mi(x::ExprColumn, seen) = any(arg -> _sb_term_refs_mi(arg, seen), getargs(x))
_sb_term_refs_mi(_, _seen) = false

# `known` holds the values of the declarations read so far.
_sb_mi_training_values(x, df=nothing) =
    _sb_mi_training_values(x, df, _BRMDeclarationTable{Any}())
_sb_mi_training_values(x::Number, _df, _known) = x
_sb_mi_training_values(x::NamedColumn, df, known) =
    get!(() -> _sb_mi_declared_values(x, df, known), known, x)
function _sb_mi_declared_values(x::NamedColumn, df, known)
    plan = _sb_mi_predictor_plan(x)
    !isnothing(plan) && return isnothing(df) ? plan.values : _brm_df_column(df, plan.source)
    rhs = _sb_mi_assignment_rhs(x)
    !isnothing(rhs) && return _sb_mi_assigned_values(rhs, df, known)
    if parent(x) isa DataColumn
        return isnothing(df) ? _sb_materialize_vec(x) : _brm_df_column(df, name(x))
    end
    # A complete observed likelihood retains its original data-backed LHS.
    # Its distribution parameters are not inputs to the observed values.
    op = parent(x)
    if op isa ExprColumn && getf(op) === (~)
        lhs = first(getargs(op, 2))
        if lhs isa NamedColumn && parent(lhs) isa DataColumn
            return isnothing(df) ? _sb_materialize_vec(lhs) : _brm_df_column(df, name(lhs))
        end
    end
    throw(ArgumentError("sbimpl: cannot fit fixed observed-only transform anchors " *
                        "through model value `$(name(x))`"))
end
_sb_mi_training_values(x::ExprColumn, df, known) = _brm_data_call(
    getf(x), map(a -> _sb_mi_training_values(a, df, known), getargs(x)),
    map(a -> _sb_mi_training_values(a, df, known), getkwargs(x)))

# The right-hand side of an assignment is model code, so its calls compute what
# they compute in the model: `M * v` is the matrix product, whose every row
# reads each missing entry of `v`, and not `M .* v`.
_sb_mi_assigned_values(x, df, known) = _sb_mi_training_values(x, df, known)
# The whole dimension of an index, `X[:, 1]`.
_sb_mi_assigned_values(x::Colon, _df, _known) = x
function _sb_mi_assigned_values(x::ExprColumn, df, known)
    args = map(a -> _sb_mi_assigned_values(a, df, known), getargs(x))
    kwargs = map(a -> _sb_mi_assigned_values(a, df, known), getkwargs(x))
    refuse(reason) = throw(ArgumentError("sbimpl: cannot fit fixed observed-only " *
        "transform anchors through `$(sprint(_show_bare, x))`: $reason"))
    value = try
        _brm_assigned_call(getf(x), args, kwargs)
    catch err
        refuse("Julia could not compute it from the training data, in which a completed " *
            "covariate's missing entries are `missing` " *
            "($(first(eachline(IOBuffer(sprint(showerror, err))))))")
    end
    value === nothing && refuse("it has no Julia method for the training data, in " *
        "which a completed covariate's missing entries are `missing`")
    something(value)
end

# `raw` holds the training values of `inner`, `missing` in each row that reads a
# missing entry.
function _sb_mi_transform_constants(kind::Symbol, inner, raw)
    observed = collect(Float64, skipmissing(raw))
    make_error = message -> ArgumentError("sbimpl: missing covariate transform: $message; " *
        "$(length(observed)) of the $(length(raw)) values of `$(sprint(_show_bare, inner))` " *
        "read observed entries alone")
    kind === :missing_center && return (;
        mean=_brm_fit_mean_numeric(observed, :predictor, :center, make_error), scale=1.0)
    _brm_fit_zscale_numeric(observed, :predictor, make_error)
end

# A predictor transform is shared across LPs using the same logical term.
# StanBlocks requires a single definition, including when the column is a
# runtime transform rather than a precomputed data vector.
function _sb_mi_predictor_assignment!(stmts, cn::Symbol, rhs)
    statement = Expr(:(=), cn, rhs)
    for held in stmts
        held isa Expr && held.head === :(=) && first(held.args) === cn || continue
        held == statement || _brm_generated_name_shared("sbimpl", cn, rhs)
        return cn
    end
    push!(stmts, statement)
    cn
end

function _sb_emit_mi_transform!(stmts, data, kind::Symbol, inner, cn::Symbol)
    mean_key, scale_key = Symbol(cn, :_mean), Symbol(cn, :_scale)
    ctx = get(data, _SB_PREPROC_KEY, nothing)
    frozen = ctx isa _SBPreprocContext ? get(ctx.frozen, mean_key, nothing) : nothing
    isnothing(frozen) || frozen.kind === kind || error(
        "sbimpl: fitted missing covariate transform `$cn` changed kind")
    fit = isnothing(frozen) ?
        _sb_mi_transform_constants(kind, inner, _sb_mi_training_values(inner)) : frozen.const_.fit
    data[mean_key], data[scale_key] = fit.mean, fit.scale
    _sb_record_preproc!(data, mean_key,
        PreprocEntry(kind, (; fit, scale_key), inner, false))
    value = _sb_scalar_expr(inner, data)
    transformed = kind === :missing_center ? :($value - $mean_key) :
        :(($value - $mean_key) / $scale_key)
    _sb_mi_predictor_assignment!(stmts, cn, transformed)
end

# `coef * col` under `~`: a sampled coefficient times a data column is an
# ASSIGNMENT-path expression (`lp = coef * col`, emitted as `.*`), not a `~`
# formula summand -- the `scalar*data` LP escape hatch was dropped in 84434c7 so
# the product has exactly one spelling. Reject that shape with the exact remedy;
# Products of data/completed covariates remain formula summands with their own
# population coefficient; completed values are evaluated inside the model.
function _sb_predictor_term!(stmts, data, ::typeof(*), t; target=nothing, kwargs...)
    if _sb_term_refs_param(t)
        lp = isnothing(target) ? "<lp>" : string(target)
        error("sbimpl: a `~` predictor RHS multiplies a sampled coefficient by a data " *
              "column (a `coef * col` term); that is an assignment, not a formula summand. " *
              "Write it with `=` instead of `~`: `$lp = <coef> * <col>` (emitted as `.*`), " *
              "not `$lp ~ 0 + <coef> * <col>`.")
    end
    _sb_materialize_protect_term!(stmts, data, *, t)
end

# Recursively materialize an ExprColumn / NamedColumn tree into a plain
# vector, walking only data-backed leaves. Used by the wrapper predictors
# (protect / zscale / etc) to compute their column at transpile time.
_sb_materialize_vec(x::Number) = x
_sb_materialize_vec(x::NamedColumn) = _materialize_named(x, parent(x))
_materialize_named(_, d::DataColumn) = parent(d)
function _materialize_named(x, declaration::ExprColumn)
    if getf(declaration) === (~)
        lhs = first(getargs(declaration))
        lhs isa NamedColumn && parent(lhs) isa DataColumn && return parent(parent(lhs))
    end
    error("sbimpl: cannot materialize NamedColumn `$(name(x))` -- only raw data columns supported inside `protect` / `zscale` / `center` / `standardize`")
end
_materialize_named(x, _) = error(
    "sbimpl: cannot materialize NamedColumn `$(name(x))` -- only raw data columns supported inside `protect` / `zscale` / `center` / `standardize`")
_sb_materialize_vec(x::ExprColumn) = _brm_data_call(
    getf(x), map(_sb_materialize_vec, getargs(x)), map(_sb_materialize_vec, getkwargs(x)))
_sb_materialize_vec(x) = error("sbimpl: cannot materialize $(typeof(x)) inside wrapper predictor")

# The value of a formula term, one per row.
_sb_term_rows(values, _term) = collect(Float64, values)
_sb_term_rows(::Number, term) = error(
    "sbimpl: `$term` is one number, and a formula term needs one value per row. " *
    "Use it with a data column, `w / $term`; the intercept `1` is the constant term")

_n_obs_name(t::NamedColumn) = _n_obs_named_data(t, parent(t))
_n_obs_name(_) = nothing
_n_obs_named_data(t, ::DataColumn) = name(t)
_n_obs_named_data(args...) = nothing

_sb_n_obs_probe(terms) = begin
    for t in terms
        n = _n_obs_name(t)
        isnothing(n) || return n
    end
    nothing
end

# A probe name is usable in `num_elements(<name>)` only if it is a live numeric
# Stan datum. Tier 1a (`_sb_n_obs_probe`) is unguarded and can name a raw
# categorical/string column whose emitted Stan form is a derived label — the raw
# column is non-numeric and is dropped before the SlicModel — so the caller
# validates tier 1a's answer with this before using it, falling through to the
# numeric-guarded tiers otherwise.
_sb_probe_is_live_numeric(data, k::Symbol) =
    haskey(data, k) && data[k] isa AbstractVector{<:Real}

# Tier 1b of the intercept length probe (see `_sb_predictor_col(::Int, …)`):
# descend into WRAPPED population terms for a data-backed column of this
# formula's own row axis. Only consulted when the narrow probe above found
# nothing, so it can never displace an existing tier-1 answer — it only ever
# replaces a downstream GUESS (the consuming likelihood's N, or hash order)
# with a column the formula itself names.
#
# A candidate must be a flat real vector still present in `data`: a wrapper's
# inner column can be non-numeric (`factor(vessel)` over strings) or dropped by
# its own emitter, and `num_elements(...)` needs a live numeric Stan datum.
_sb_n_obs_probe_deep(terms, data) = begin
    for t in terms
        n = _n_obs_name_deep(t, data)
        isnothing(n) || return n
    end
    nothing
end
# Tier 2b of the intercept length probe (see `_sb_predictor_col(::Int, …)`):
# the per-row level index a categorical peer's own block emits. Named, not read:
# `_sb_emit_cat!` writes `<c>_idx` when the direct terms are emitted, after
# this probe runs, and StanBlocks resolves the extent at transpile time.
_sb_cat_index_probe(direct_terms) = begin
    for t in direct_terms
        isnothing(_sb_cat_levels(t)) || return Symbol(name(t), :_idx)
    end
    nothing
end

_n_obs_name_deep(_t, _data) = nothing
_n_obs_name_deep(t::NamedColumn, data) = begin
    parent(t) isa DataColumn || return nothing
    k = name(t)
    (haskey(data, k) && data[k] isa AbstractVector{<:Real}) ? k : nothing
end
_n_obs_name_deep(t::ExprColumn, data) = begin
    getf(t) === (~) && return nothing
    for a in getargs(t)
        n = _n_obs_name_deep(a, data)
        isnothing(n) || return n
    end
    for v in values(getkwargs(t))
        n = _n_obs_name_deep(v, data)
        isnothing(n) || return n
    end
    nothing
end
# An indexed read `x[i]` has its index's row axis; `x` holds one value per group.
_n_obs_name_deep(t::ExprColumn{typeof(getindex)}, data) =
    length(getargs(t)) == 2 ? _n_obs_name_deep(last(getargs(t)), data) :
        invoke(_n_obs_name_deep, Tuple{ExprColumn,Any}, t, data)
# So has a field read at positions: the axes of `hsgp(x, z; at=pos)` are a
# table of locations, and `pos` has the rows.
_n_obs_name_deep(t::ExprColumn{typeof(hsgp)}, data) =
    haskey(getkwargs(t), :at) ? _n_obs_name_deep(getkwargs(t).at, data) :
        invoke(_n_obs_name_deep, Tuple{ExprColumn,Any}, t, data)

# Tier 1c of the intercept length probe (see `_sb_predictor_col(::Int, …)`):
# a `(… | g)` term names this formula's row axis outright. The grouping factor
# IS the frame, so `g`'s per-row index column — the same `<g>_idx` the ranef
# block itself is about to consume — has exactly the formula's length. That is
# the whole fix for an intercept-only per-subject formula in a two-axis model:
# the answer was already a local in `_sb_linear_predictor!`, one `ran_terms`
# away, while the probe fell through to guessing.
#
# Sizing goes through `_sb_ensure_group_data!`, NOT a re-derivation of the
# index name: that helper is the single source of truth both the ID prepass and
# the plain-block emitter already call, it is idempotent by contract, and
# routing through it is what keeps this probe from drifting out of lockstep
# with the name the ranef block actually declares.
#
# Group shapes with no single per-row index column fall through to the later
# tiers rather than guessing: `mm(...)` spreads each row across several
# memberships, so it has no `<g>_idx` of the formula's length to offer.
_sb_group_n_obs_probe(data, ran_terms) = begin
    for rt in ran_terms
        _, _, desc = _sb_ranef_parts(rt)
        n = _sb_group_row_idx(data, desc)
        isnothing(n) || return n
    end
    nothing
end
_sb_group_row_idx(data, g::NamedColumn) = first(_sb_ensure_group_data!(data, g))
_sb_group_row_idx(data, g::Tuple{NamedColumn,NamedColumn}) = _sb_ensure_group_data!(data, g).idx_name
_sb_group_row_idx(_data, _g) = nothing

_sb_any_data_symbol(data, target=nothing) = begin
    isempty(data) && error("sbimpl: can't emit `rep_vector(1., n)` — no data column seen yet. Make sure an observed `~` comes before the intercept-only predictor, or, if it is a single constant, declare it directly as a scalar parameter with its own prior (`x ~ <distribution>`).")
    # Prefer a flat length-N vector (numeric / integer) so `num_elements(...)` in
    # Stan resolves to an int. Skip ragged `Vector{<:AbstractVector}` layouts
    # (a downstream `-ext`'s `dose_times`) which StanBlocks serializes as a
    # `tuple(vector, array[] int)` that Stan's `num_elements` rejects.
    #
    # The pick is `Dict` HASH ORDER, so it is only meaningful when every
    # candidate has the same length — i.e. a single-frame model, where any
    # answer is right and real `~ 1` formulas depend on this tier. Once the
    # candidates span SEVERAL lengths the model has more than one row axis and
    # this is a coin flip: `num_elements(...)` is a runtime extent, so stanc
    # accepts the losing side and it dies as a dimension error on every
    # log-density evaluation instead of at lowering. Measured while handling
    # snag `two-axis-brm-an-9881c01b`: the same two-axis fixture picked the
    # RIGHT axis, then the WRONG one, after dropping a single unrelated column
    # from a NEIGHBOURING formula. So refuse rather than guess (decision
    # `0mt4q2s`) — the earlier tiers already resolve every case a formula can
    # state for itself, and this message names the frames it could not choose
    # between.
    first_hit = nothing
    # Keyed by length, so the message names each distinct row axis once. Hash
    # order does not leak into it: the entries are sorted by length below.
    by_len = Dict{Int,Symbol}()
    for (k, v) in data
        _sb_is_side_channel_key(k) && continue
        hit = _flat_vec_key(k, v)
        isnothing(hit) && continue
        isnothing(first_hit) && (first_hit = hit)
        get!(by_len, length(v), hit)
    end
    if length(by_len) > 1
        where_ = isnothing(target) ? "an intercept-only predictor" : "predictor `$target`"
        frames = join(("$n (e.g. `$k`)" for (n, k) in sort!(collect(by_len); by=first)), ", ")
        error(
            "sbimpl: cannot determine the row axis for $where_. The intercept is its ",
            "ONLY term — no covariate of any kind, no group term — and no observed ",
            "likelihood references its target, so there is nothing in the formula to ",
            "size the intercept from, and this model spans SEVERAL row axes, with ",
            "candidate lengths $frames. Picking one would be a guess that stanc accepts ",
            "and that then fails as a dimension error on every log-density evaluation. ",
            "An intercept-only predictor is a single constant, so the clearest fix is to ",
            "declare it directly as a scalar parameter with its own prior — ",
            "`$(isnothing(target) ? "loc" : target) ~ <distribution>` (e.g. `Normal(0, 1)`) — ",
            "which broadcasts wherever it is used and needs no row axis. If it is instead ",
            "meant to vary across a frame, name a column from that frame so its length is known.")
    end
    isnothing(first_hit) || return first_hit
    # No flat vector anywhere: only side-channels (or nothing) remain, so no
    # row axis exists to size the intercept from. The historical fallback
    # returned the first non-preproc key, which an unconditioned program could
    # resolve to a constructor side-channel (`__brm_emission_bindings__`) that
    # never reaches Stan's data dict — a cryptic downstream failure. Fail here
    # with the same guidance as the no-data case above.
    for k in keys(data)
        _sb_is_side_channel_key(k) || return k
    end
    error("sbimpl: can't emit `rep_vector(1., n)` — no data column seen yet. Make sure an observed `~` comes before the intercept-only predictor, or, if it is a single constant, declare it directly as a scalar parameter with its own prior (`x ~ <distribution>`).")
end

# Every reserved constructor side-channel keyed in `data` during emission (all
# popped before the SlicModel is built). Data-iterating helpers must skip all
# of them, not just the preproc dict: with no observation bound, the fallback
# tiers above would otherwise mistake a side-channel for a sizing column.
_sb_is_side_channel_key(k::Symbol) =
    k === _SB_COMPONENT_NAMES_KEY ||
    k === _SB_PREPROC_KEY || k === _SB_BINDINGS_KEY || k === _SB_CELL_FORMULA_BINDINGS_KEY ||
    k === _SB_THRESHOLD_LOCATED_KEY || k === _SB_HYPER_PLANS_KEY ||
    k === _SB_TOTAL_PLANS_KEY || k === _SB_S2Z_PLANS_KEY ||
    k === _SB_HS_PLANS_KEY || k === _SB_GROUP_COLUMNS_KEY ||
    k === _SB_SKIPPED_ROWS_KEY || k === _SB_KERNEL_OUTPUT_READS_KEY ||
    k === _SB_STICK_CELLS_KEY || k === _SB_MEMBER_CV_KEY || k === _SB_REPLAY_KEY

# Return `k` if `v` is a flat (non-ragged) vector, else `nothing` — replaces
# the old `_is_flat_vec` Bool predicate so the caller composes via the
# returned value rather than a branch on the test.
_flat_vec_key(k, ::AbstractVector{<:AbstractVector}) = nothing
_flat_vec_key(k, ::AbstractVector) = k
_flat_vec_key(_k, _v) = nothing


# ---- likelihood emitters: `y ~ Normal(loc, sigma)` etc. ----------------------

function _sb_grouped_argument_ports!(ports, argument::NamedColumn, lengths)
    backing = parent(argument)
    if backing isa DataColumn
        raw = parent(backing)
        raw isa AbstractVector{<:AbstractVector} || return false
        ports[name(argument)] = argument
        return _sb_grouped_port_broadcasts(argument, length.(raw), lengths)
    end
    # A kernel result is one cell per subject, so it slices per observed group
    # exactly like ragged data. Its subject grouping is irrelevant here: a
    # no-random-effects panel has none, yet its result is just as ragged.
    isnothing(_sb_kernel_producer(argument)) || (ports[name(argument)] = argument)
    false
end
_sb_grouped_argument_ports!(_ports, _argument, _lengths) = false
# Whether a grouped data argument has singleton groups to broadcast over the
# observed groups' `lengths`. An omitted response has no observed lengths: its
# data arguments are read as they are grouped.
function _sb_grouped_port_broadcasts(argument, actual, lengths)
    length(actual) == length(lengths) &&
        all(pair -> first(pair) == last(pair) || first(pair) == 1,
            zip(actual, lengths)) || error(
        "sbimpl: observation argument `$(name(argument))` has group lengths " *
        "$actual; expected $lengths")
    actual != lengths
end
_sb_grouped_port_broadcasts(_argument, _actual, ::Nothing) = false
# A row-wise callable (`addprop`) gives one group's rows the values it gives
# them over all rows, so it runs in the cell like arithmetic. Applied to the
# whole flattened argument, it would run once per group, every group's rows
# each time.
function _sb_grouped_argument_ports!(ports, argument::ExprColumn, lengths)
    _rk_rowwise_callable(getf(argument)) || return false
    foreach(a -> _sb_grouped_argument_ports!(ports, a, lengths), getargs(argument))
    !isempty(ports)
end

# The grouped ports of an observation argument evaluated per observed group,
# or `nothing` when the argument is read in place.
function _sb_grouped_ports(argument, lengths)
    ports = Dict{Symbol,NamedColumn}()
    _sb_grouped_argument_ports!(ports, argument, lengths) ? ports : nothing
end

# Whether a law reads a value grouped per subject — a kernel (`@plate`) result
# or pre-grouped data — in any argument or keyword: the values the argument
# plates above slice per group.
_sb_reads_grouped_value(_x) = false
_sb_reads_grouped_value(x::NamedColumn) =
    !isnothing(_sb_kernel_producer(x)) ||
    (parent(x) isa DataColumn && parent(parent(x)) isa AbstractVector{<:AbstractVector})
_sb_reads_grouped_value(x::ExprColumn) =
    any(_sb_reads_grouped_value, getargs(x)) ||
    any(_sb_reads_grouped_value, values(getkwargs(x)))

_sb_grouped_argument!(stmts, data, target, argument, index) =
    _sb_grouped_argument!(stmts, data, target, get(data, target, nothing),
                          argument, index)
_sb_grouped_argument!(_stmts, _data, _target, _response, argument, _index) = argument
function _sb_grouped_argument!(stmts, data, target,
                               response::AbstractVector{<:AbstractVector},
                               argument, index)
    ports = _sb_grouped_ports(argument, length.(response))
    isnothing(ports) ? argument :
        _sb_grouped_argument_plate!(stmts, data, target, target, argument, index, ports)
end
# An omitted model-scope response has no groups of its own. Its computed
# argument runs over the cells of a value it reads: a kernel result's, which
# are the cells that value was computed on, else grouped data's.
function _sb_grouped_argument!(stmts, data, target, ::Nothing, argument, index)
    ports = _sb_grouped_ports(argument, nothing)
    isnothing(ports) && return argument
    names = sort!(collect(keys(ports)))
    kernel = findfirst(n -> !isnothing(_sb_kernel_producer(ports[n])), names)
    _sb_grouped_argument_plate!(stmts, data, target,
        names[something(kernel, 1)], argument, index, ports)
end

# Evaluate a computed observation argument one group at a time, in a plate over
# the observed `cells` (the bound response) and the argument's grouped ports. When `cells` names one of those ports (an
# omitted model-scope response), that port's cell is the observed cell.
function _sb_grouped_argument_plate!(stmts, data, target, cells, argument, index, ports)
    expression = _sb_scalar_expr(argument, data)
    names = sort!(collect(keys(ports)))
    taken = Set{Symbol}(keys(data))
    _brm_cell_value_refs!(taken, Expr(:block, stmts...))
    _brm_cell_value_refs!(taken, expression)
    entry = _rk_ast_fresh_name("$(target)_argument_$index", taken)
    params = [_rk_ast_fresh_name("$(entry)_cell_$i", taken) for i in eachindex(names)]
    own = findfirst(==(cells), names)
    observed = isnothing(own) ? _rk_ast_fresh_name("$(entry)_observed", taken) :
        params[own]
    for (name, param) in zip(names, params)
        # Materialize singleton cells on the observed cell's row axis before
        # applying elementwise arithmetic or calling an exact vector law.
        rows = param === observed ? param : :(num_elements($param) == 1 ?
            rep_vector($param[1], num_elements($observed)) : $param)
        expression = _sb_subst_sym(expression, name, rows)
    end
    iterables, formals = isnothing(own) ? ((cells, names...), (observed, params...)) :
        (names, params)
    plate = Expr(:do, Expr(:call, :plate, iterables...),
        Expr(:->, Expr(:tuple, formals...), Expr(:block, expression)))
    push!(stmts, Expr(:call, :~, entry, plate))
    NamedColumn(entry, MissingColumn())
end

function _sb_likelihood!(stmts, target::Symbol, rhs::ExprColumn, data; needs_cdf=false)
    f = getf(rhs)
    args = Tuple(map(enumerate(getargs(rhs))) do (index, argument)
        _sb_grouped_argument!(stmts, data, target, argument, index)
    end)
    kwargs = getkwargs(rhs)
    if !needs_cdf && f isa Type{<:NegativeBinomial2} && isempty(kwargs) &&
            length(args) == 2 && _sb_declares_link(first(args), log)
        # The bare mean remains available wherever another expression reads it.
        mu, phi = args
        eta = _brm_lp_emitted_name(name(mu), log)
        return _sb_lik_stan_exprs!(stmts, target, :neg_binomial_2_log,
                                   (eta, _sb_scalar_expr(phi, data)))
    end
    # An omitted response is only drawn, never scored: it keeps the
    # probability-scale law, whose draw StanBlocks can type without its data.
    if !needs_cdf && isempty(kwargs) && !isnothing(get(data, target, nothing))
        fused = _sb_logit_likelihood!(stmts, target, f, args, data)
        fused === nothing || return fused
    end
    emitted = _sb_lik_family!(stmts, target, f, args, kwargs, data)
    # Without a wrapper every row observes an exact value.
    needs_cdf || _sb_check_family_by_evidence(target, rhs, data)
    emitted
end

# The logit of a probability the model writes as the logistic of `x`, as a Stan
# expression, or `nothing` when `arg` is not provably one. Three spellings give
# the same value: the `p` of a `logit(p) ~ ...` declaration (emitted as
# `p = inv_logit(logit_p)`), an inline `logistic(x)` or `logistic.(x)`, and an
# assignment `p = logistic(x)` (followed through further assignments). Reading
# such a probability on the logit scale keeps a density finite wherever the
# exact one is: on the probability scale, `1 - inv_logit(x)` rounds to zero
# from x ≈ 37 and `inv_logit(x)` underflows from x ≈ -745.
_sb_logit_scale(_arg, _data) = nothing
function _sb_logit_scale(arg::NamedColumn, data)
    _sb_declares_link(arg, LogExpFunctions.logit) &&
        return _brm_lp_emitted_name(name(arg), LogExpFunctions.logit)
    payload = parent(arg)
    payload isa ExprColumn{typeof(assign)} || return nothing
    _sb_logit_scale(last(getargs(payload, 2)), data)
end
function _sb_logit_scale(arg::ExprColumn, data)
    f = getf(arg)
    f = f isa _BRMBroadcastCall ? f.f : f
    f === LogExpFunctions.logistic && isempty(getkwargs(arg)) &&
        length(getargs(arg)) == 1 || return nothing
    _sb_scalar_expr(only(getargs(arg)), data)
end

# `1 - p` for a probability `p` that is the logistic of `x`: `inv_logit(-x)`,
# exact where the difference cancels. `_sb_stan_complement` reads `p` as
# lowered (a model-scope argument already lowered, a `@plate` cell's law, an
# omitted response's law; `_sb_julia_stan_call(::typeof(-), …)`),
# `_sb_probability_complement` reads it as the model wrote it.
_sb_stan_complement(p) =
    something(_sb_julia_stan_call(-, (1, p)), Expr(:call, :-, 1, p))
function _sb_probability_complement(p, data)
    x = _sb_logit_scale(p, data)
    x === nothing ? _sb_stan_complement(_sb_scalar_expr(p, data)) :
        _sb_negated_inv_logit(x)
end

# A model-scope `1 - p` (or `1 .- p`) over such a probability, or `nothing`.
_sb_logistic_complement(_f, _args, _data) = nothing
_sb_logistic_complement(f::_BRMBroadcastCall, args, data) =
    _sb_logistic_complement(f.f, args, data)
function _sb_logistic_complement(::typeof(-), args, data)
    length(args) == 2 && first(args) isa Real && isone(first(args)) ||
        return nothing
    x = _sb_logit_scale(last(args), data)
    x === nothing ? nothing : _sb_negated_inv_logit(x)
end

# A Bernoulli or binomial observation whose success probability is the logistic
# of `x` is scored by Stan's logit-native log-pmf of `x`, so it stays exact at
# every finite `x` (`p` itself stays available to other readers); `nothing`
# leaves every other observation to `_sb_lik_family!`. A mean-precision
# beta-binomial keeps its family and reads the complement on the logit scale
# (`_sb_lik_family!(::Type{<:BetaBinomial2})`). Callers keep the
# probability-scale family where a CDF is needed: Stan's logit forms have none.
_sb_logit_likelihood!(_stmts, _target, _family, _args, _data) = nothing
function _sb_logit_likelihood!(stmts, target, ::Type{<:Bernoulli},
                               args::Tuple{Any}, data)
    x = _sb_logit_scale(only(args), data)
    x === nothing && return nothing
    _sb_coerce_bernoulli_response!(data, target, "Bernoulli")
    _sb_lik_stan_exprs!(stmts, target, :bernoulli_logit, (x,))
end
function _sb_logit_likelihood!(stmts, target, ::Type{<:Binomial},
                               args::Tuple{Any,Any}, data)
    trials = _sb_scalar_expr(first(args), data)
    x = _sb_logit_scale(last(args), data)
    x === nothing && return nothing
    _sb_lik_stan_exprs!(stmts, target, :binomial_logit, (trials, x))
end

_sb_weight_data_key(target::Symbol) = Symbol(:brm_weight_, target)

function _sb_weight_data!(data, target::Symbol,
                          plan::_BRMObservationWeightPlan)
    key = _sb_weight_data_key(target)
    haskey(data, key) && error(
        "sbimpl: reserved derived weight key `$key` collides with a model/data " *
        "column; rename that column")
    data[key] = plan.values
    _sb_record_preproc!(data, key, PreprocEntry(
        :observation_weight, (; kind=plan.kind, response=target),
        plan.source, false))
    key
end

function _sb_analytic_weighted_likelihood!(stmts, target::Symbol,
                                           distribution::ExprColumn,
                                           weight_key::Symbol, data)
    family = getf(distribution)
    family isa Type && family <: Normal || error(
        "sbimpl: `AnalyticWeights` currently support only `Normal` observations; " *
        "response `$target` uses `$family`")
    args = map(a -> _sb_scalar_expr(a, data), getargs(distribution))
    normal_args = _sb_stan_dist_args(family, args)
    length(normal_args) == 2 || error(
        "sbimpl: internal Normal lowering for analytic weights expected two " *
        "arguments, got $(length(normal_args))")
    location, scale = normal_args
    weighted_scale = Expr(:call, Symbol("./"), scale,
                          Expr(:call, :sqrt, weight_key))
    _sb_lik_stan_exprs!(stmts, target, :normal, (location, weighted_scale))
end

function _sb_objective_weighted_likelihood!(stmts, target::Symbol,
                                            distribution::ExprColumn,
                                            weight_key::Symbol, data; needs_cdf=false)
    # Translate the ordinary distribution exactly once, then wrap that call.
    # Parameterization/composition adapters and custom likelihood hooks thereby
    # work under weights without another constructor catalogue.
    translated = Any[]
    _sb_likelihood!(translated, target, distribution, data; needs_cdf)
    sites = findall(stmt -> Meta.isexpr(stmt, :call) &&
                    length(stmt.args) == 3 && stmt.args[1] === :~ &&
                    stmt.args[2] === target, translated)
    length(sites) == 1 || error(
        "sbimpl: objective weights on `$target` require one translated " *
        "observation site, got $(length(sites))")
    statement = translated[only(sites)]
    rhs = statement.args[3]
    Meta.isexpr(rhs, :call) || error(
        "sbimpl: weighted observation `$target` did not lower to a distribution call")
    positional = Any[arg for arg in rhs.args[2:end]
                     if !Meta.isexpr(arg, :parameters)]
    keywords = Any[arg for arg in rhs.args[2:end]
                  if Meta.isexpr(arg, :parameters)]
    statement.args[3] = Expr(:call, :weighted, keywords...,
                             rhs.args[1], weight_key, positional...)
    append!(stmts, translated)
end

# An omitted response (no `target` data) emits the same statement: StanBlocks
# then forward-simulates it from the law the fitted predictive draw uses.
function _sb_likelihood!(stmts, target::Symbol,
                         rhs::ExprColumn{typeof(weighted)}, data; needs_cdf=false)
    response = get(data, target, nothing)
    isnothing(response) || response isa AbstractVector || error(
        "sbimpl: weighted response `$target` must be an observed vector, got " *
        "$(typeof(response))")
    plan = _brm_observation_weight_plan(
        rhs, target, response; prefix="sbimpl")
    isnothing(plan) && error("sbimpl: internal weighted response was not planned")
    weight_key = _sb_weight_data!(data, target, plan)
    if plan.kind === :analytic
        _sb_analytic_weighted_likelihood!(
            stmts, target, plan.distribution, weight_key, data)
    else
        _sb_objective_weighted_likelihood!(
            stmts, target, plan.distribution, weight_key, data; needs_cdf)
    end
end
_sb_likelihood!(stmts, target, rhs, _) =
    error("sbimpl: likelihood RHS for `$target` must be an ExprColumn (got $(typeof(rhs)))")

# Wrapper families override this seam for response evidence. Ordinary
# constructor keywords go through the same complete-call rewrite as priors;
# they must not become SLIC declaration metadata and disappear from density.
function _sb_lik_family!(stmts, target, fam, args, kwargs::NamedTuple, data)
    isempty(kwargs) && return _sb_lik_family!(stmts, target, fam, args, data)
    positional = map(value -> _sb_scalar_expr(value, data), args)
    keywords = map(value -> _sb_scalar_expr(value, data), kwargs)
    rhs = _sb_stan_distribution_call(fam, positional, keywords)
    push!(stmts, Expr(:call, :~, target, rhs))
end

# One dispatch per likelihood family. Each method states the Stan name and
# implicitly the arity (by destructuring `args`). Julia constructor arguments
# are normalized centrally by `_sb_stan_dist_args` before they reach the Stan
# call, so model density, predictive RNG and pointwise log-likelihood all see
# the same exact parameterization.
_sb_lik_stan_exprs!(stmts, target, name, arg_exprs) =
    push!(stmts, Expr(:call, :~, target, Expr(:call, name, arg_exprs...)))

_sb_lik_stan!(stmts, target, name::Symbol, args, data) =
    _sb_lik_stan_exprs!(
        stmts, target, name, map(a -> _sb_scalar_expr(a, data), args))

# The response of a continuous law is a vector of reals in Stan, also when the
# data hold whole numbers, such as delays in days.
function _sb_real_response!(data, target)
    response = get(data, target, nothing)
    response isa AbstractVector{<:Integer} && (data[target] = Float64.(response))
    nothing
end

# `y ~ OrderedLogistic(eta)`: cumulative-link ordinal likelihood. Allocates
# `ordered[K-1]` cutpoints (K = max(y)) with a std_normal prior via typed-LHS,
# then emits `y ~ ordered_logistic(eta, cutpoints)` — dispatches against
# Stan's built-in `ordered_logistic_lpmf` (surfaced into SB's @builtin_module).
function _sb_lik_family!(stmts, target, ::Type{<:OrderedLogistic}, args::Tuple{Any}, data)
    y_raw = data[target]
    y = _as_int_vec(y_raw)
    isnothing(y) && error(
        "sbimpl: `OrderedLogistic` expects integer outcome data for `$target`, got $(typeof(y_raw))"
    )
    n_levels = maximum(y)
    # No `n_levels >= 2` guard: one uniform emission. At a single observed level
    # `n_cut == 0`, so this emits `ordered[0]` cutpoints and
    # `ordered_logistic(eta, cutpoints)` — both Stan-valid (`ordered[0]`
    # constructs; `ordered_logistic_lpmf(1 | eta, empty)` contributes 0). A
    # single-level outcome degenerates to a zero-information likelihood rather
    # than a shape-conditional error.
    cut_name = Symbol(target, :_cutpoints)
    n_cut = _sb_threshold_count!(data, cut_name, n_levels - 1)
    push!(stmts, :($cut_name::ordered[$n_cut] ~ std_normal()))
    eta_expr = _sb_scalar_expr(args[1], data)
    push!(stmts, :($target ~ ordered_logistic($eta_expr, $cut_name)))
end

# An ordinal response's threshold count, the level count minus one, is data named
# after its thresholds (`<thresholds>_length`), so one Stan program serves every
# level count (user principle `0ikeidi`).
function _sb_threshold_count!(data, thresholds::Symbol, n::Int)
    key = Symbol(thresholds, :_length)
    data[key] = n
    key
end

_sb_ordinal_structure_code(::Cumulative) = 1
_sb_ordinal_structure_code(::StoppingRatio) = 2
_sb_ordinal_structure_code(::Type{Cumulative}) = 1
_sb_ordinal_structure_code(::Type{StoppingRatio}) = 2
function _sb_ordinal_structure_code(x::ExprColumn)
    _sb_ordinal_structure_code(_brm_ordinal_tag(x, OrdinalStructure; prefix="sbimpl"))
end
_sb_ordinal_structure_code(x) = error(
    "sbimpl: ordinal structure must be `Cumulative()` or `StoppingRatio()`, " *
    "got $(typeof(x))")

_sb_ordinal_link_code(::LogitLink) = 1
_sb_ordinal_link_code(::ProbitLink) = 2
_sb_ordinal_link_code(::CloglogLink) = 3
_sb_ordinal_link_code(::Type{LogitLink}) = 1
_sb_ordinal_link_code(::Type{ProbitLink}) = 2
_sb_ordinal_link_code(::Type{CloglogLink}) = 3
function _sb_ordinal_link_code(x::ExprColumn)
    _sb_ordinal_link_code(_brm_ordinal_tag(x, OrdinalLink; prefix="sbimpl"))
end
_sb_ordinal_link_code(x) = error(
    "sbimpl: ordinal link must be `LogitLink()`, `ProbitLink()`, or " *
    "`CloglogLink()`, got $(typeof(x))")

function _sb_ordinal_threshold_predictors!(data, target, raw, n_obs)
    raw isa Tuple || error(
        "sbimpl: `Ordinal(...; per_threshold=...)` expects a tuple of raw " *
        "numeric columns, for example `per_threshold=(treat,)`")
    names = Symbol[]
    for term in raw
        term isa NamedColumn && parent(term) isa DataColumn || error(
            "sbimpl: `Ordinal(...; per_threshold=...)` currently accepts only " *
            "raw numeric data columns; got $(typeof(term))")
        key = name(term)
        values = parent(parent(term))
        values isa AbstractVector{<:Real} || error(
            "sbimpl: ordinal threshold predictor `$key` must be numeric, got " *
            "$(typeof(values))")
        length(values) == n_obs || error(
            "sbimpl: ordinal threshold predictor `$key` has $(length(values)) " *
            "rows; outcome `$target` has $n_obs")
        all(isfinite, values) || error(
            "sbimpl: ordinal threshold predictor `$key` contains non-finite values")
        data[key] = collect(Float64, values)
        _sb_record_preproc!(data, key, PreprocEntry(
            :ordinal_threshold_predictor, nothing, key, false))
        push!(names, key)
    end
    Tuple(names)
end

function _sb_ordinal_discrimination_expr(raw, data)
    if raw isa Real
        isfinite(raw) && raw > 0 || error(
            "sbimpl: ordinal discrimination must be finite and strictly " *
            "positive, got $(repr(raw))")
    elseif raw isa NamedColumn && parent(raw) isa DataColumn
        values = parent(parent(raw))
        values isa AbstractVector{<:Real} && all(x -> isfinite(x) && x > 0, values) ||
            error("sbimpl: ordinal discrimination data `$(name(raw))` must " *
                  "contain only finite positive values")
    end
    _sb_scalar_expr(raw, data)
end

# Typed structure/link composition. Cumulative thresholds are ordered;
# stopping-ratio stage intercepts are deliberately unconstrained by ordering.
# A fixed eta intercept is non-identifiable with either threshold vector, so
# the new surface rejects it (the legacy OrderedLogistic shorthand remains
# unchanged for compatibility).
function _sb_lik_family!(stmts, target, ::Type{<:Ordinal},
                         args::Tuple{Any,Any,Any}, kwargs::NamedTuple, data)
    raw = _sb_ordinal_observed(target, data)
    prepared_response = _brm_response_levels(target, raw; prefix="sbimpl")
    levels = prepared_response.fit.levels
    n_levels = prepared_response.fit.n_levels
    # No `n_levels >= 2` guard: one uniform emission. At a single observed level
    # `n_cut == 0` — `ordered[0]`/`vector[0]` thresholds, all Stan-valid,
    # degenerating to a zero-information likelihood rather than a shape error.
    data[target] = prepared_response.response
    _sb_record_preproc!(data, target, PreprocEntry(
        :ordinal_outcome, (; levels, n_levels), target, true))
    law = _sb_ordinal_law!(stmts, target, args, kwargs, data, n_levels, length(raw))
    _sb_lik_stan_exprs!(stmts, target, law.family, law.args)
end

function _sb_ordinal_observed(target, data)
    raw = get(data, target, nothing)
    raw isa AbstractVector || error(
        "sbimpl: `Ordinal` expects an observed outcome vector for `$target`, " *
        "got $(typeof(raw))")
    raw
end

# `y_min ~ coarsened(Ordinal(...); upper = y_max)`: both columns are coded
# against the response's levels; the Stan family `brm_ordinal_range` reads the
# lower code as the variate and the upper code as its first argument.
function _sb_lik_family!(stmts, target, ::typeof(coarsened), args, kwargs::NamedTuple, data)
    plan = _brm_response_modifier_plan(coarsened, args, kwargs; prefix="sbimpl")
    base = plan.base
    base_args = getargs(base)
    length(base_args) in (4, 5) &&
        return _sb_coarsened_explicit!(stmts, target, plan, data)
    length(base_args) == 3 || error(
        "sbimpl: `coarsened(Ordinal($target))` takes `(structure, link, eta)` with " *
        "thresholds BRM allocates, or `(structure, link, eta, thresholds[, " *
        "discrimination])` with thresholds the model gives; got " *
        "$(length(base_args)) positional arguments")
    lower = _sb_ordinal_observed(target, data)
    upper = _brm_coarsened_upper_labels(plan.upper, data)
    prepared_response = _brm_response_levels(target, lower; prefix="sbimpl")
    levels = prepared_response.fit.levels
    n_levels = prepared_response.fit.n_levels
    lo, hi = _brm_coarsened_codes(target, levels, lower, upper; prefix="sbimpl")
    upper_key = Symbol(target, :_upper_level)
    haskey(data, upper_key) && error(
        "sbimpl: `coarsened` response `$target` codes its upper column as data " *
        "`$upper_key`, which the data already holds; rename that column")
    data[target] = lo
    data[upper_key] = hi
    _sb_record_preproc!(data, target, PreprocEntry(
        :ordinal_outcome, (; levels, n_levels), target, true))
    _sb_record_preproc!(data, upper_key, PreprocEntry(
        :coarsened_upper, (; levels, n_levels, lower=target), name(plan.upper), true))
    law = _sb_ordinal_law!(stmts, target, Tuple(base_args), getkwargs(base), data,
                           n_levels, length(lower))
    _sb_lik_stan_exprs!(stmts, target, law.range_family, (upper_key, law.args...))
end

# An `Ordinal` law's Stan family and arguments after its response is coded:
# thresholds, threshold effects, location and discrimination, shared by an
# exact response and a coarsened one.
function _sb_ordinal_law!(stmts, target, args::Tuple{Any,Any,Any},
                          kwargs::NamedTuple, data, n_levels::Int, n_obs::Int)
    structure_raw, link_raw, eta_raw = args
    structure = _sb_ordinal_structure_code(structure_raw)
    link = _sb_ordinal_link_code(link_raw)
    _brm_ordinal_has_fixed_intercept(eta_raw) && error(
        "sbimpl: `Ordinal($target)` cannot include a fixed intercept in `eta`; " *
        "the estimated thresholds already supply the location. Use `eta ~ 0 + ...`.")

    cut_name = Symbol(target, :_thresholds)
    n_cut = _sb_threshold_count!(data, cut_name, n_levels - 1)
    if structure == 1
        push!(stmts, :($cut_name::ordered[$n_cut] ~ std_normal()))
    else
        push!(stmts, :($cut_name::vector[$n_cut] ~ std_normal()))
    end

    per_threshold_raw = get(kwargs, :per_threshold, ())
    per_threshold = _sb_ordinal_threshold_predictors!(
        data, target, per_threshold_raw, n_obs)
    structure == 1 && !isempty(per_threshold) && error(
        "sbimpl: `per_threshold` is currently supported for " *
        "`StoppingRatio()` only; unrestricted cumulative category-specific " *
        "effects can make cumulative probabilities non-monotone")

    eta = _sb_scalar_expr(eta_raw, data)
    discrimination = _sb_ordinal_discrimination_expr(
        get(kwargs, :discrimination, 1.0), data)
    law_args = (eta, cut_name, discrimination, structure, link)
    # Without threshold-specific effects, use the existing family whose RNG
    # takes its row axis from eta or discrimination. Reading num_elements(y)
    # here would consume a values-free forecast mark before its sampling site.
    isempty(per_threshold) && return (;
        family=brm_ordinal_explicit, range_family=brm_ordinal_explicit_range,
        args=law_args)

    effect_name = Symbol(target, :_threshold_effect)
    X_name = Symbol(target, :_threshold_X)
    beta_name = Symbol(target, :_threshold_beta)
    n_terms = length(per_threshold)
    push!(stmts, Expr(:(=), X_name, Expr(:call, :hcat, per_threshold...)))
    # Stan's std_normal_lpdf is not matrix-vectorised. Reuse BRM's
    # array-of-vectors standard-normal prior, then rebuild a K-1 by p matrix
    # through the measured ranef_b_matrix helper for the design multiply.
    push!(stmts, :($beta_name::vector[$n_cut,$n_terms] ~ multi_std_normal()))
    beta_matrix = Expr(:call, :adjoint,
        Expr(:call, :ranef_b_matrix, beta_name))
    push!(stmts, Expr(:(=), effect_name,
        Expr(:call, :*, X_name, beta_matrix)))
    (; family=:brm_ordinal, range_family=:brm_ordinal_range,
        args=(law_args..., effect_name))
end
# Explicit thresholds: `y ~ Ordinal(structure, link, eta, thresholds[,
# discrimination])`. The model states the thresholds (a declared vector with its
# own prior, or data), so BRM allocates none; the response holds the category
# codes 1:(length(thresholds) + 1), which keeps every category the thresholds
# define, observed or not. `per_threshold` effects are threshold effects of the
# implicit thresholds; with explicit thresholds the model writes them into the
# vector it passes.
function _sb_lik_family!(stmts, target, ::Type{<:Ordinal},
                         args::Union{NTuple{4,Any},NTuple{5,Any}}, kwargs::NamedTuple, data)
    law = _sb_ordinal_explicit_law(target, args, kwargs, data)
    raw = get(data, target, nothing)
    raw isa AbstractVector || error(
        "sbimpl: `Ordinal` expects an observed outcome vector for `$target`, " *
        "got $(typeof(raw))")
    data[target] = _brm_ordinal_codes(target, raw; prefix="sbimpl")
    # The family is BRM's own binding (as in a cell), not a name the caller's
    # model module must export.
    push!(stmts, Expr(:call, :~, target, Expr(:call, brm_ordinal_explicit, law...)))
end

# An explicit-threshold `Ordinal`'s Stan arguments: eta, thresholds,
# discrimination (the fifth argument or `discrimination=`, one by default) and
# the structure and link codes, shared by an exact response and a coarsened one.
function _sb_ordinal_explicit_law(target, args, kwargs::NamedTuple, data)
    structure_raw, link_raw, eta_raw, thresholds_raw = args
    structure = _sb_ordinal_structure_code(structure_raw)
    link = _sb_ordinal_link_code(link_raw)
    for key in keys(kwargs)
        key === :discrimination || error(
            "sbimpl: `Ordinal($target)` with explicit thresholds takes only the " *
            "`discrimination` keyword, got `$key`" * (key === :per_threshold ?
                "; write threshold effects into the thresholds you pass" : ""))
    end
    length(args) == 5 && haskey(kwargs, :discrimination) && error(
        "sbimpl: `Ordinal($target)` got its discrimination twice, as the fifth " *
        "argument and as `discrimination=`")
    discrimination = _sb_ordinal_discrimination_expr(
        length(args) == 5 ? args[5] : get(kwargs, :discrimination, 1.0), data)
    (_sb_scalar_expr(eta_raw, data), _sb_scalar_expr(thresholds_raw, data),
     discrimination, structure, link)
end

# `y_min ~ coarsened(Ordinal(structure, link, eta, thresholds[, d]); upper =
# y_max)`: both columns hold category codes 1:(length(thresholds) + 1), as the
# explicit form's response does, so no level table codes them and an
# unobserved category stays in the model. Each row's upper code must not be
# below its lower one (refused here, naming the row); a code beyond the
# thresholds is refused by the Stan program's data check.
function _sb_coarsened_explicit!(stmts, target, plan, data)
    law = _sb_ordinal_explicit_law(target, Tuple(getargs(plan.base)),
        getkwargs(plan.base), data)
    lower = _sb_ordinal_observed(target, data)
    upper_name = name(plan.upper)
    lo, hi = _brm_coarsened_explicit_codes(target, lower,
        _brm_coarsened_upper_labels(plan.upper, data), upper_name; prefix="sbimpl")
    data[target] = lo
    data[upper_name] = hi
    push!(stmts, Expr(:call, :~, target,
        Expr(:call, brm_ordinal_explicit_range, upper_name, law...)))
end
_sb_lik_family!(_, target, ::Type{<:Ordinal}, args, ::NamedTuple, _) = error(
    "sbimpl: `Ordinal($target)` takes `(structure, link, eta)` with thresholds BRM " *
    "allocates, or `(structure, link, eta, thresholds[, discrimination])` with " *
    "thresholds the model gives; got $(length(args)) positional arguments")

_sb_lik_family!(stmts, target, ::Type{<:ZeroInflatedPoisson},
                args::Tuple{Any,Any}, data) =
    _sb_lik_stan!(stmts, target, :zero_inflated_poisson, args, data)

_sb_lik_family!(stmts, target, ::Type{<:HurdlePoisson},
                args::Tuple{Any,Any}, data) =
    _sb_lik_stan!(stmts, target, :hurdle_poisson, args, data)

function _sb_lik_family!(stmts, target, ::Type{<:BinomialLogit},
                         args::Tuple{Any,Any}, data)
    response = get(data, target, nothing)
    # An omitted response has no values to validate against its trials.
    if !isnothing(response)
        response isa AbstractVector || error(
            "sbimpl: `BinomialLogit` expects an observed vector for `$target`")
        trials = _brm_materialize_count_argument(
            first(args), length(response), "BinomialLogit trial count";
            prefix="sbimpl")
        _brm_validate_binomial_response(response, trials, target; prefix="sbimpl")
    end
    _sb_lik_stan!(stmts, target, :binomial_logit, args, data)
end

# Bernoulli / BernoulliLogit 0/1 responses reach Stan as `int` data. A
# float or Bool 0/1 column is the natural way to write binary outcomes
# (`y = [0.0, 1.0]`), but passed through untouched it emits a real
# observation whose sized-token GQ draw
# `bernoulli_logit_rng(<real token>, mu)` matches no StanBlocks overload
# and dies inside the tracer with `tracetype not defined`
# (snag brm-sbbrmi-berno-18aeccfe). Coerce here so density, pointwise
# log-lik and RNG paths all see the `int[n]` token the sized-token
# `bernoulli[_logit]_rng(int[n], …)` overloads expect; anything outside
# 0/1 fails loudly at lowering instead of inside the StanBlocks tracer.
_sb_is_bernoulli_value(::Bool) = true
_sb_is_bernoulli_value(v::Real) = v == 0 || v == 1
_sb_is_bernoulli_value(_) = false
function _sb_coerce_bernoulli_response!(data, target, family::AbstractString)
    response = get(data, target, nothing)
    # An omitted response has no values to coerce or validate.
    isnothing(response) && return nothing
    response isa AbstractVector || error(
        "sbimpl: `$family` expects an observed vector for `$target`, got " *
        "$(typeof(response))")
    bad = findfirst(v -> !_sb_is_bernoulli_value(v), response)
    isnothing(bad) || error(
        "sbimpl: `$family` response `$target` must contain only 0/1 values, " *
        "got $(repr(response[bad])) at row $bad")
    data[target] = Int.(response)
    nothing
end
function _sb_lik_family!(stmts, target, ::Type{<:Bernoulli},
                         args::Tuple{Any}, data)
    _sb_coerce_bernoulli_response!(data, target, "Bernoulli")
    _sb_lik_stan!(stmts, target, :bernoulli, args, data)
end
function _sb_lik_family!(stmts, target, ::Type{<:BernoulliLogit},
                         args::Tuple{Any}, data)
    _sb_coerce_bernoulli_response!(data, target, "BernoulliLogit")
    _sb_lik_stan!(stmts, target, :bernoulli_logit, args, data)
end

_sb_von_mises_observations(data, target) = begin
    raw = get(data, target, nothing)
    raw isa AbstractVector || error(
        "sbimpl: von-Mises likelihood expects an observed vector for `$target`, " *
        "got $(typeof(raw))")
    all(y -> y isa Real && isfinite(y), raw) || error(
        "sbimpl: von-Mises outcome `$target` must contain only finite real values")
    raw
end

function _sb_validate_von_mises!(data, target, mu, kappa;
                                 interval=nothing, principal=false)
    raw = _sb_von_mises_observations(data, target)
    if kappa isa Real
        isfinite(kappa) && kappa > 0 || error(
            "sbimpl: von-Mises concentration `kappa` must be finite and strictly " *
            "positive, got $(repr(kappa))")
    end
    if principal
        lo, hi = interval
        bad = findfirst(y -> !(lo <= y < hi), raw)
        isnothing(bad) || error(
            "sbimpl: `CircularVonMises($target)` observation $(repr(raw[bad])) " *
            "at index $bad is outside the half-open interval " *
            "[$lo, $hi)")
    elseif mu isa Real
        lo, hi = mu - Float64(pi), mu + Float64(pi)
        bad = findfirst(y -> !(lo <= y <= hi), raw)
        isnothing(bad) || error(
            "sbimpl: `VonMises($target)` observation $(repr(raw[bad])) at index " *
            "$bad is outside Distributions.jl support [$lo, $hi] for mu=$mu")
    end
    nothing
end

# Distributions.jl's exact constructor semantics. One positional argument is
# kappa (mu defaults to zero), while the two-argument form is `(mu, kappa)`.
# The custom lpxf adds the moving-support/strict-domain guards before calling
# native Stan `von_mises_lpdf`, and supplies matching pointwise/RNG hooks.
function _sb_lik_family!(stmts, target, ::Type{<:VonMises}, args, data)
    length(args) in (1, 2) || error(
        "sbimpl: `VonMises` expects `VonMises(kappa)` or " *
        "`VonMises(mu, kappa)`, got $(length(args)) positional arguments")
    arg_exprs = map(a -> _sb_scalar_expr(a, data), args)
    mu, kappa = _sb_stan_dist_args(VonMises, arg_exprs)
    _sb_validate_von_mises!(data, target, mu, kappa)
    _sb_lik_stan_exprs!(
        stmts, target, :brm_von_mises, (mu, kappa, 0.0, 0.0, 0))
end

function _sb_lik_family!(stmts, target, ::Type{<:CircularVonMises},
                         args::Tuple{Any,Any}, kwargs::NamedTuple, data)
    mu, kappa = map(a -> _sb_scalar_expr(a, data), args)
    interval = _brm_circular_interval(kwargs)
    _sb_validate_von_mises!(data, target, mu, kappa;
                            interval, principal=true)
    lo, hi = interval
    _sb_lik_stan_exprs!(
        stmts, target, :brm_von_mises, (mu, kappa, lo, hi, 1))
end
_sb_lik_family!(_, target, ::Type{<:CircularVonMises}, args, ::NamedTuple, _) = error(
    "sbimpl: `CircularVonMises($target)` expects exactly two positional " *
    "arguments `(mu, kappa)`, got $(length(args))")

_sb_inverse_gaussian_observations(data, target) = begin
    raw = get(data, target, nothing)
    raw isa AbstractVector || error(
        "sbimpl: inverse-Gaussian likelihood expects an observed vector for " *
        "`$target`, got $(typeof(raw))")
    all(y -> y isa Real && isfinite(y) && y > 0, raw) || error(
        "sbimpl: inverse-Gaussian outcome `$target` must contain only finite " *
        "strictly positive values")
    raw
end

function _sb_validate_inverse_gaussian!(data, target, mu, lambda)
    _sb_inverse_gaussian_observations(data, target)
    if mu isa Real
        isfinite(mu) && mu > 0 || error(
            "sbimpl: inverse-Gaussian mean `mu` must be finite and strictly " *
            "positive, got $(repr(mu))")
    end
    if lambda isa Real
        isfinite(lambda) && lambda > 0 || error(
            "sbimpl: inverse-Gaussian shape `lambda` must be finite and " *
            "strictly positive, got $(repr(lambda))")
    end
    nothing
end

# Distributions.jl's exact constructor semantics. Zero arguments is the unit
# `(1, 1)`, one positional argument is `mu` (`lambda` defaults to one), while
# the two-argument form is `(mu, lambda)` — already Stan's order, so the
# two-argument form passes through unchanged. A dedicated StanBlocks
# `inverse_gaussian` builtin does not exist, hence the `brm_inverse_gaussian`
# custom density above rather than a `_sb_stan_dist_name` table entry.
function _sb_lik_family!(stmts, target, ::Type{<:InverseGaussian}, args, data)
    length(args) in (1, 2) || error(
        "sbimpl: `InverseGaussian` expects `InverseGaussian(mu)` or " *
        "`InverseGaussian(mu, lambda)`, got $(length(args)) positional arguments")
    arg_exprs = map(a -> _sb_scalar_expr(a, data), args)
    mu, lambda = _sb_stan_dist_args(InverseGaussian, arg_exprs)
    _sb_real_response!(data, target)
    _sb_validate_inverse_gaussian!(data, target, mu, lambda)
    _sb_lik_stan_exprs!(stmts, target, :brm_inverse_gaussian, (mu, lambda))
end

# Reference-class categorical regression. The user supplies one named scalar
# LP per non-reference class; the fitted outcome level order determines which
# class each argument owns. A leading all-zero row fixes class 1 as the
# reference. StanBlocks' categorical-logit contract is matrix[K, N], one
# observation's K logits per column, so transpose the row-wise hcat carrier.
function _sb_lik_family!(stmts, target, ::Type{<:CategoricalLogit},
                         args::Tuple, data)
    # No `isempty(args)` guard: one uniform emission. A single-level outcome has
    # zero non-reference classes, so 0 predictors is the correct arity for it —
    # `hcat(zero_reference)` is a `matrix[1, N]` and `categorical_logit` over one
    # category is Stan-valid (contributes 0). The `expected_n_levels` check below
    # still rejects a genuine predictor/level mismatch at K >= 2.
    raw = get(data, target, nothing)
    raw isa AbstractVector || error(
        "sbimpl: `CategoricalLogit` expects an observed outcome vector for " *
        "`$target`, got $(typeof(raw))")
    prepared_response = _brm_response_levels(target, raw; prefix="sbimpl")
    levels = prepared_response.fit.levels
    n_levels = prepared_response.fit.n_levels
    block = length(args) == 1 && only(args) isa ExprColumn{typeof(_brm_class_logits)} ?
        only(getargs(only(args))) : nothing
    if !isnothing(block)
        # A class block: one linear predictor column per non-reference class,
        # its count the Stan data `<target>_nonreference`.
        count = _sb_class_count_name(target)
        get(data, count, nothing) == n_levels - 1 || error(
            "sbimpl: internal: `CategoricalLogit($target)`'s class block was " *
            "sized for $(get(data, count, nothing)) non-reference classes, but " *
            "the response has $n_levels levels")
        data[target] = prepared_response.response
        _sb_record_preproc!(data, target, PreprocEntry(
            :categorical_outcome, (; levels, n_levels, count), target, true))
        logits_name = Symbol(target, :_categorical_logits)
        zero_reference = :(rep_vector(0., num_elements($target)))
        # Stan's `append_col(vector, matrix)`: the zero reference, then the
        # block's `matrix[N, K - 1]`.
        row_logits = Expr(:call, :append_col, zero_reference, _sb_scalar_expr(block, data))
        push!(stmts, Expr(:(=), logits_name, Expr(:call, :adjoint, row_logits)))
        push!(stmts, :($target ~ categorical_logit($logits_name)))
        return
    end
    # No `n_levels >= 2` guard: one uniform emission (see the arity note above).
    expected_n_levels = length(args) + 1
    n_levels == expected_n_levels || error(
        "sbimpl: `CategoricalLogit($target)` observed $n_levels outcome levels " *
        "but received $(length(args)) non-reference predictors; expected " *
        "$(n_levels - 1). Outcome level order is $(collect(levels)).")

    data[target] = prepared_response.response
    _sb_record_preproc!(data, target, PreprocEntry(
        :categorical_outcome, (; levels, n_levels), target, true))

    logits_name = Symbol(target, :_categorical_logits)
    zero_reference = :(rep_vector(0., num_elements($target)))
    eta_exprs = map(args) do argument
        expr = _sb_scalar_expr(argument, data)
        # Keep established vector predictor programs unchanged. General scalar
        # parameters, constants, and expressions are broadcast to the response
        # row axis before assembling the class-logit matrix.
        if argument isa NamedColumn && parent(argument) isa ExprColumn &&
           _brm_operation_role(parent(argument)) === :predictor
            expr
        else
            Expr(:call, :brm_joint_mean_rows, expr, Expr(:call, :num_elements, target))
        end
    end
    row_logits = Expr(:call, :hcat, zero_reference, eta_exprs...)
    push!(stmts, Expr(:(=), logits_name, Expr(:call, :adjoint, row_logits)))
    push!(stmts, :($target ~ categorical_logit($logits_name)))
end

# Mean/precision Beta-binomial convenience surface. Shape lowering stays in
# the emitted expression so scalar, vector, and linked-predictor arguments all
# share one method and StanBlocks can synthesize matching lpmfs/RNG paths.
# A mean that is the logistic of `x` gives its second shape as
# `inv_logit(-x) .* precision` (`_sb_probability_complement`).
function _sb_lik_family!(stmts, target, ::Type{<:BetaBinomial2},
                         args::Tuple{Any,Any,Any}, data)
    trials, mean, precision = map(a -> _sb_scalar_expr(a, data), args)
    alpha = Expr(:call, Symbol(".*"), mean, precision)
    beta = Expr(:call, Symbol(".*"),
                _sb_probability_complement(args[2], data), precision)
    push!(stmts, Expr(:call, :~, target,
        Expr(:call, :beta_binomial, trials, alpha, beta)))
end

# Distributions.jl expresses a location-scale Student-t as
# `LocationScale(loc, scale, TDist(nu))`. The prior path already supports this
# composition; likelihoods use the same lowering to Stan's
# `student_t(nu, loc, scale)` rather than rejecting the wrapper family.
function _sb_lik_family!(stmts, target, ::Type{<:LocationScale},
                         args::Tuple{Any,Any,Any}, data)
    loc, scale, base = _sb_location_scale_parts(args)
    rhs = _sb_affine_call(loc, scale, base, value -> _sb_scalar_expr(value, data))
    push!(stmts, Expr(:call, :~, target, rhs))
end
# Single source of truth: Julia Distribution type -> Stan distribution
# function name. Both the likelihood path (`_sb_lik_family!` below) and
# the scalar-prior path (`_sb_emit_prior!` above) consult this. Adding
# a new family adds one entry here and both routes pick it up.
_sb_stan_dist_name(::Type{<:Normal})              = :normal
_sb_stan_dist_name(::Type{<:Cauchy})              = :cauchy
# Distributions.jl's `TDist(nu)` is 1-arg (df only); Stan's `student_t`
# is 3-arg (nu, mu, sigma). The name maps directly; the arg-shape
# adjustment is the `_sb_stan_dist_args` override below.
_sb_stan_dist_name(::Type{<:TDist})               = :student_t
_sb_stan_dist_name(::Type{<:Exponential})         = :exponential
_sb_stan_dist_name(::Type{<:Gamma})               = :gamma
_sb_stan_dist_name(::Type{<:Beta})                = :beta
_sb_stan_dist_name(::Type{<:Uniform})             = :uniform
_sb_stan_dist_name(::Type{<:LogNormal})           = :lognormal
_sb_stan_dist_name(::Type{<:Laplace})             = :double_exponential
_sb_stan_dist_name(::Type{<:Logistic})            = :logistic
_sb_stan_dist_name(::Type{<:Gumbel})              = :gumbel
_sb_stan_dist_name(::Type{<:Chisq})               = :chi_square
_sb_stan_dist_name(::Type{<:Frechet})             = :frechet
_sb_stan_dist_name(::Type{<:Rayleigh})            = :rayleigh
_sb_stan_dist_name(::Type{<:SkewNormal})          = :skew_normal
_sb_stan_dist_name(::Type{<:Pareto})              = :pareto
_sb_stan_dist_name(::Type{<:Erlang})              = :gamma
_sb_stan_dist_name(::Type{<:Arcsine})             = :beta
_sb_stan_dist_name(::Type{<:NormalCanon})         = :normal
_sb_stan_dist_name(::Type{<:SkewDoubleExponential}) = :skew_double_exponential
_sb_stan_dist_name(::Type{<:SkewedExponentialPower}) = :skew_double_exponential
_sb_stan_dist_name(::Type{<:Weibull})             = :weibull
_sb_stan_dist_name(::Type{<:InverseGamma})        = :inv_gamma
_sb_stan_dist_name(::Type{<:Bernoulli})           = :bernoulli
_sb_stan_dist_name(::Type{<:BernoulliLogit})      = :bernoulli_logit
_sb_stan_dist_name(::Type{<:Binomial})            = :binomial
_sb_stan_dist_name(::Type{<:BinomialLogit})       = :binomial_logit
_sb_stan_dist_name(::Type{<:BetaBinomial})        = :beta_binomial
_sb_stan_dist_name(::Type{<:Poisson})             = :poisson
_sb_stan_dist_name(::Type{<:NegativeBinomial})    = :neg_binomial
# Composition families. Distributions `Multinomial(n, p)` -> Stan
# `multinomial(obs | probs, N)` (StanBlocks' 3-arg builtin; N explicit); the
# per-row `int[n,K]` response form shares `probs` across rows.
_sb_stan_dist_name(::Type{<:Multinomial})         = :multinomial
_sb_stan_dist_name(::Type{<:DirichletMultinomial}) = :dirichlet_multinomial
_sb_stan_dist_name(::Type{<:Categorical})         = :categorical
_sb_stan_dist_name(::Type{<:NegativeBinomial2})   = :neg_binomial_2
_sb_stan_dist_name(::Type{<:BetaBinomial2})      = :beta_binomial
_sb_stan_dist_name(::Type) = nothing
_sb_stan_dist_name(_) = nothing

# Per-family argument normalization between Julia constructors and native Stan
# distributions.  Inputs here are already-lowered Stan expressions.  Besides
# parameterization changes, preserve Distributions.jl's shorter constructor
# forms rather than emitting an invalid native-Stan arity.
_sb_stan_dist_args(::Type, args) = args
_sb_stan_dist_args(_constructor, args) = args

# Outcome structure derived from observed data: these families read the
# response VALUES at lowering time (outcome levels for `Ordinal` /
# `OrderedLogistic` / `CategoricalLogit`, per-row counts for `Multinomial`),
# so they cannot lower for an unconditioned observation (response omitted) —
# or as a prior, which reaches the same seam. Fail here with guidance instead
# of the generic "no Stan translation" error or a downstream stanc type error.
# Their fitted likelihoods use dedicated `_sb_lik_family!` methods and never
# reach this. `BetaBinomial2` is not one of them: its outcome structure is its
# trials argument, so an omitted response, a `@plate` cell's law and a
# combinator's family take the generic translation below
# (`beta_binomial(n, mean .* precision, (1 - mean) .* precision)`).
const _SBValueStructuredFamily =
    Union{OrderedLogistic,Ordinal,CategoricalLogit,Multinomial}
_sb_stan_distribution_call(::Type{T}, args, kwargs) where
        {T<:_SBValueStructuredFamily} =
    error("sbimpl: `$(nameof(T))` derives outcome structure from observed " *
          "response values and cannot lower for an unconditioned observation " *
          "(response omitted from the data). Bind the response column to fit " *
          "this family; prior draws for it are not supported.")
# An `Ordinal` with explicit thresholds reads no response values: the model's
# thresholds fix its categories. So an omitted response (prior and predictive
# draws) lowers, to the same `brm_ordinal_explicit` law an observed one uses.
# The tags arrive as the call `_sb_scalar_expr` spells (`Cumulative()` with the
# evaluated type as its head).
function _sb_stan_distribution_call(::Type{<:Ordinal},
        args::Union{NTuple{4,Any},NTuple{5,Any}}, kwargs)
    tag(x) = Meta.isexpr(x, :call) && length(x.args) == 1 ? first(x.args) : x
    for key in keys(kwargs)
        key === :discrimination || error(
            "sbimpl: `Ordinal` with explicit thresholds takes only the " *
            "`discrimination` keyword, got `$key`")
    end
    discrimination = length(args) == 5 ? args[5] : get(kwargs, :discrimination, 1.0)
    Expr(:call, brm_ordinal_explicit, args[3], args[4], discrimination,
        _sb_ordinal_structure_code(tag(args[1])), _sb_ordinal_link_code(tag(args[2])))
end
"""
    _sb_stan_distribution_call(constructor, args, kwargs)

Translate a Julia distribution call to one Stan family-call AST. `args` and
`kwargs` already contain lowered model/data expressions. The default uses the
existing family-name and positional-argument translations. Extend this hook
when a factory's keywords or constructor semantics require an AST rewrite;
the same method is used by scalar priors and observations. Declaration bounds
are separate and are not passed as constructor keywords.
"""
_sb_stan_distribution_call(constructor, args, kwargs) =
    _sb_stan_distribution_call_keywords(constructor, args, kwargs)
# Whether `constructor` has a Stan family name or call rewrite of its own.
_sb_has_stan_translation(constructor) = !isnothing(_sb_stan_dist_name(constructor)) ||
    which(_sb_stan_distribution_call, Tuple{Core.Typeof(constructor),Any,Any}) !==
        which(_sb_stan_distribution_call, Tuple{Any,Any,Any})
function _sb_stan_distribution_call_keywords(constructor, args, ::NamedTuple{()})
    family = _sb_stan_dist_name(constructor)
    isnothing(family) && error(
        "sbimpl: distribution `$constructor` has no Stan translation; " *
        "define `_sb_stan_dist_name` or `_sb_stan_distribution_call`")
    Expr(:call, family, _sb_stan_dist_args(constructor, args)...)
end
_sb_stan_distribution_call_keywords(constructor, _args, kwargs) = error(
    "sbimpl: distribution `$constructor` needs a Stan translation for constructor " *
    "keywords $(keys(kwargs)); define `_sb_stan_distribution_call` to rewrite " *
    "the complete call (SLIC sampling keywords describe the declaration)")

_sb_stan_reciprocal(x) = Expr(:call, Symbol("./"), 1.0, x)
_sb_stan_success_odds(p) =
    Expr(:call, Symbol("./"), p, Expr(:call, :-, 1.0, p))

_sb_stan_dist_args(::Type{<:Normal}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:Normal}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Cauchy}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:Cauchy}, args::Tuple{Any}) = (args[1], 1.0)

# `TDist(nu)` is standard Student-t; Stan requires explicit location/scale.
_sb_stan_dist_args(::Type{<:TDist}, args::Tuple{Any}) = (args[1], 0, 1)

# `BetaBinomial2(trials, mean, precision)` reparameterizes to native
# `beta_binomial(trials, mean*precision, (1-mean)*precision)`, with
# `inv_logit(-x)` for `1 - mean` when the lowered mean is `inv_logit(x)`
# (`_sb_stan_complement`). Mirrors the likelihood emission exactly (same
# expressions, same order); untyped `args` so both Tuple (likelihood-side) and
# Vector (prior-side) callers normalize.
function _sb_stan_dist_args(::Type{<:BetaBinomial2}, args)
    length(args) == 3 || error(
        "sbimpl: `BetaBinomial2` needs `(trials, mean, precision)`; got " *
        "$(length(args)) argument(s)")
    trials, mean, precision = args[1], args[2], args[3]
    alpha = Expr(:call, Symbol(".*"), mean, precision)
    beta = Expr(:call, Symbol(".*"), _sb_stan_complement(mean), precision)
    (trials, alpha, beta)
end

# Composition follows the base distribution's value support. The backend's
# ordinary translation and StanBlocks' CDF/CCDF dispatch determine whether the
# requested operation exists; no separate list of approved families is needed.
_sb_cdf_support_kind(::Type{Distributions.Continuous}) = :continuous
_sb_cdf_support_kind(::Type{Distributions.Discrete}) = :discrete

function _sb_composed_family(wrapper, args)
    length(args) in (1, 3) || error(
        "sbimpl: `$wrapper` expects a base distribution and either keyword ",
        "bounds or positional `(lower, upper)` bounds, got $(length(args)) arguments")
    base = _as_expr_column(first(args))
    isnothing(base) && error(
        "sbimpl: `$wrapper` first argument must be a distribution call, got ",
        "$(typeof(first(args)))")
    shape = _brm_distribution_shape(base)
    isnothing(shape) && error(
        "sbimpl: `$wrapper` needs value-support metadata for `$(getf(base))`")
    first(shape) === Distributions.Univariate || error(
        "sbimpl: `$wrapper` needs a scalar CDF/CCDF; `$(getf(base))` has joint value shape")
    (; distribution=base, kind=_sb_cdf_support_kind(last(shape)))
end

# An infinite bound on its own side is an open end, as in
# `Distributions.truncated`: a lower `-Inf` and an upper `Inf` are `nothing`. The
# other infinity (a lower bound of `Inf`) leaves no values and stays a bound.
_sb_open_bounds(lower, upper) = (_brm_open_endpoint(lower, -Inf) ? nothing : lower,
                                 _brm_open_endpoint(upper, Inf) ? nothing : upper)

function _sb_wrapper_bounds(wrapper, args, kwargs::NamedTuple)
    plan = _brm_response_modifier_plan(
        wrapper, args, kwargs; prefix="sbimpl")
    isnothing(plan) && error(
        "sbimpl: internal unsupported response modifier `$wrapper`")
    _sb_open_bounds(plan.lower, plan.upper)
end

_sb_bound_data(x::Real, _data) = x
_sb_bound_data(x::AbstractVector{<:Real}, _data) = x
_sb_bound_data(x::AbstractVector{<:AbstractVector{<:Real}}, _data) = x
_sb_bound_data(x::NamedColumn, data) = _sb_bound_data_named(x, parent(x), data)
_sb_bound_data_named(_x, d::DataColumn, _data) = parent(d)
_sb_bound_data_named(x, backing, _data) = error(
    "sbimpl: bound `$(name(x))` must be backed by observed data, got $(typeof(backing))")
_sb_bound_data(x, _data) = error(
    "sbimpl: bounds must be numeric literals or observed data columns, got $(typeof(x))")

_sb_composed_values(x::AbstractVector{<:AbstractVector}) =
    collect(Iterators.flatten(x))
_sb_composed_values(x) = x

function _sb_validate_bound_segments(wrapper, target, label, y, b)
    y isa AbstractVector{<:AbstractVector} || return nothing
    b isa Real && return nothing
    b isa AbstractVector{<:AbstractVector} || error(
        "sbimpl: `$wrapper` $label bound for ragged response `$target` must " *
        "be scalar or have the same ragged grouping")
    length(b) == length(y) && length.(b) == length.(y) || error(
        "sbimpl: `$wrapper` $label bound for ragged response `$target` has " *
        "group lengths $(length.(b)); expected $(length.(y))")
    nothing
end

function _sb_validate_bounds(wrapper, target, lower, upper, data; check_order=true)
    # An unbound observation has no response values to validate. Its bounds
    # still need ordinary type/order checks.
    raw_y = get(data, target, nothing)
    y = _sb_composed_values(raw_y)
    for (label, bound) in ((:lower, lower), (:upper, upper))
        isnothing(bound) && continue
        raw_b = _sb_bound_data(bound, data)
        _sb_validate_bound_segments(wrapper, target, label, raw_y, raw_b)
        b = _sb_composed_values(raw_b)
        !isnothing(y) && b isa AbstractVector && length(b) != length(y) && error(
            "sbimpl: `$wrapper` $label bound has $(length(b)) rows but response ",
            "`$target` has $(length(y))")
    end
    if check_order && !isnothing(lower) && !isnothing(upper)
        lo = _sb_composed_values(_sb_bound_data(lower, data))
        hi = _sb_composed_values(_sb_bound_data(upper, data))
        ok = if lo isa AbstractVector || hi isa AbstractVector
            all(lo .<= hi)
        else
            lo <= hi
        end
        ok || error("sbimpl: `$wrapper` lower bounds must not exceed upper bounds")
    end
    nothing
end

function _sb_validate_composed_support(wrapper, target, lower, upper, kind, data)
    y = _sb_composed_values(get(data, target, nothing))
    lo = isnothing(lower) ? nothing :
        _sb_composed_values(_sb_bound_data(lower, data))
    hi = isnothing(upper) ? nothing :
        _sb_composed_values(_sb_bound_data(upper, data))
    if kind === :discrete
        (isnothing(y) || (eltype(y) <: Integer && !(eltype(y) <: Bool))) || error(
            "sbimpl: `$wrapper` discrete base family requires an integer response, ",
            "got $(eltype(y)) for `$target`")
        for (label, bound) in ((:lower, lower), (:upper, upper))
            isnothing(bound) && continue
            b = _sb_composed_values(_sb_bound_data(bound, data))
            all(v -> v isa Integer && !(v isa Bool), b isa AbstractVector ? b : (b,)) ||
                error("sbimpl: `$wrapper` discrete $label bounds must be integers")
        end
    end
    isnothing(y) && return nothing
    all(eachindex(y)) do i
        lov = lo isa AbstractVector ? lo[i] : lo
        hiv = hi isa AbstractVector ? hi[i] : hi
        (isnothing(lov) || lov <= y[i]) && (isnothing(hiv) || y[i] <= hiv)
    end || error(
        "sbimpl: `$wrapper` response `$target` contains values outside its bounds")
    nothing
end

# StanBlocks decision 1wd43wt: one base-family token plus compile-time optional
# `lower` / `upper` kwargs. Spell only PRESENT bounds. This is semantically the
# same HOF call as an explicit `nothing`, and it matters for a ragged response:
# the producer groups every supplied kwarg before resolving the HOF variant, so
# asking it to group literal `nothing` has no Stan type and cannot transpile.
function _sb_composed_stan_call!(stmts, target, base, data)
    translated = Any[]
    # Bounds and mixture components also use the base CDF/CCDF, which Stan
    # provides for neg_binomial_2 only on the mean scale.
    _sb_likelihood!(translated, target, base.distribution, data; needs_cdf=true)
    sites = findall(stmt -> Meta.isexpr(stmt, :call) &&
        length(stmt.args) == 3 && stmt.args[1] === :~ && stmt.args[2] === target,
        translated)
    length(sites) == 1 || error(
        "sbimpl: response composition on `$target` requires one translated observation site")
    statement = popat!(translated, only(sites))
    append!(stmts, translated)
    rhs = statement.args[3]
    Meta.isexpr(rhs, :call) || error(
        "sbimpl: response composition on `$target` requires a distribution call")
    any(arg -> Meta.isexpr(arg, :parameters), rhs.args[2:end]) && error(
        "sbimpl: nested response composition on `$target` needs a family with " *
        "positional CDF/CCDF arguments; the translated base has bound keywords")
    (; name=rhs.args[1], args=rhs.args[2:end])
end

# A mixture response's membership statement, emitted with density terms by
# `_sb_lik_family!`, re-pointed at the evidence a wrapper gives each row: a
# censored row's membership reads its components' CDF or CCDF at the bound, an
# interval row's their mass over the interval. Truncation divides every
# component of a row by one normalizer, so its membership stays the density's.
# Wrappers over any other family find no membership record and change nothing.
_sb_mixture_evidence_membership(record, ::Val{:truncated}, lower, upper) = nothing
_sb_mixture_evidence_membership(record, ::Val{:censored}, lower, upper) =
    record.censored[(!isnothing(lower), !isnothing(upper))]
_sb_mixture_evidence_membership(record, ::Val{:interval_censored}, lower, upper) =
    record.interval

_sb_mixture_bound_rows(bound, ::Val{:discrete}, rows, data) =
    Expr(:call, :brm_mixture_rows_int, _sb_scalar_expr(bound, data), rows)
function _sb_mixture_bound_rows(bound, ::Val{:continuous}, rows, data)
    expr = _sb_scalar_expr(bound, data)
    Expr(:call, :brm_joint_mean_rows, expr isa Integer ? Float64(expr) : expr, rows)
end

function _sb_mixture_membership_evidence!(stmts, target, native, producer,
                                          lower, upper, kind, data)
    record = _sb_mixture_membership(native.name)
    isnothing(record) && return nothing
    udf = _sb_mixture_evidence_membership(record, Val(producer), lower, upper)
    isnothing(udf) && return nothing
    key = _brm_mixture_membership_name(target)
    site = findfirst(s -> Meta.isexpr(s, :(=)) && s.args[1] === key, stmts)
    isnothing(site) && error(
        "sbimpl: internal: mixture response `$target` emitted no `$key` statement")
    rows = Expr(:call, :num_elements, target)
    bounds = Any[_sb_mixture_bound_rows(b, Val(kind), rows, data)
                 for b in (lower, upper) if !isnothing(b)]
    stmts[site] = Expr(:(=), key, Expr(:call, udf, target, bounds..., native.args...))
    nothing
end

function _sb_emit_optional_family!(stmts, target, producer, base, lower, upper, data)
    native = _sb_composed_stan_call!(stmts, target, base, data)
    _sb_mixture_membership_evidence!(stmts, target, native, producer, lower, upper,
                                     base.kind, data)
    bound_kwargs = Any[]
    isnothing(lower) || push!(bound_kwargs,
        Expr(:kw, :lower, _sb_scalar_expr(lower, data)))
    isnothing(upper) || push!(bound_kwargs,
        Expr(:kw, :upper, _sb_scalar_expr(upper, data)))
    rhs = Expr(:call, producer,
        Expr(:parameters, bound_kwargs...),
        native.name, native.args...)
    push!(stmts, Expr(:call, :~, target, rhs))
end

# A censoring threshold can be the observation itself. When that observation
# is omitted, its endpoint has no data to validate; the unchanged producer
# statement still carries it so StanBlocks owns the generative interpretation.
_sb_censored_validation_bound(bound, _target, _data) = bound
function _sb_censored_validation_bound(bound::NamedColumn, target, data)
    name(bound) === target && parent(bound) isa MissingColumn &&
        !haskey(data, target) ? nothing : bound
end

function _sb_lik_composed!(stmts, target, wrapper, producer,
                           args, kwargs::NamedTuple, data)
    base = _sb_composed_family(wrapper, args)
    base.kind === :continuous && _sb_real_response!(data, target)
    lower, upper = _sb_wrapper_bounds(wrapper, args, kwargs)

    # `truncated(D, -Inf, Inf)` and `censored(D, -Inf, Inf)` are `D`. The modifier
    # plan has refused a law that names no bound at all.
    isnothing(lower) && isnothing(upper) &&
        return _sb_likelihood!(stmts, target, base.distribution, data)
    _sb_check_family_by_outer_bound(wrapper, target, base.distribution)

    validation_lower, validation_upper = wrapper === :censored ?
        (_sb_censored_validation_bound(lower, target, data),
         _sb_censored_validation_bound(upper, target, data)) : (lower, upper)
    _sb_validate_bounds(wrapper, target, validation_lower, validation_upper, data)
    _sb_validate_composed_support(wrapper, target, validation_lower,
                                  validation_upper, base.kind, data)
    _sb_emit_optional_family!(stmts, target, producer, base, lower, upper, data)
    _sb_check_family_by_evidence(target, base.distribution, data; wrapper, lower, upper)
end

_sb_lik_family!(stmts, target, ::typeof(truncated), args, kwargs::NamedTuple, data) =
    _sb_lik_composed!(stmts, target, :truncated, :truncated, args, kwargs, data)

_sb_lik_family!(stmts, target, ::typeof(censored), args, kwargs::NamedTuple, data) =
    _sb_lik_composed!(stmts, target, :censored, :censored, args, kwargs, data)

# Genuine interval evidence uses the observed response as the lower endpoint.
# An omitted response keeps the upper-only call; StanBlocks draws the base
# predictive law and sizes it from the retained family arguments and upper.
function _sb_lik_family!(stmts, target, ::typeof(interval_censored),
                         args, kwargs::NamedTuple, data)
    length(args) == 1 || error(
        "sbimpl: `interval_censored` expects one base distribution argument")
    keys(kwargs) == (:upper,) || error(
        "sbimpl: `interval_censored` requires exactly the `upper` keyword; ",
        "the response column is the interval lower endpoint")
    base = _sb_composed_family(:interval_censored, args)
    _sb_check_family_by_outer_bound(:interval_censored, target, base.distribution)
    upper = kwargs.upper
    lower = get(data, target, nothing)
    _sb_validate_bounds(:interval_censored, target, lower, upper, data;
                        check_order=false)
    if !isnothing(lower)
        lo = _sb_composed_values(lower)
        hi = _sb_composed_values(_sb_bound_data(upper, data))
        all(eachindex(lo)) do i
            lo[i] < (hi isa AbstractVector ? hi[i] : hi)
        end || error(
            "sbimpl: `interval_censored` lower endpoints must be strictly below upper endpoints")
    end
    _sb_validate_composed_support(:interval_censored, target, lower,
                                  upper, base.kind, data)
    native = _sb_composed_stan_call!(stmts, target, base, data)
    upper_expr = _sb_scalar_expr(upper, data)
    if isnothing(lower)
        # Preserve the observation law and its retained shape input. There is
        # no lower endpoint to read: the producer must draw the fitted base
        # predictive law, without conditioning on an invented interval.
        rhs = Expr(:call, :interval_censored,
            Expr(:parameters, Expr(:kw, :upper, upper_expr)),
            Expr(:call, native.name, native.args...))
        push!(stmts, Expr(:call, :~, target, rhs))
        return nothing
    end
    _sb_check_family_by_evidence(target, base.distribution, data;
        wrapper=:interval_censored, lower=nothing, upper)
    _sb_mixture_membership_evidence!(stmts, target, native, :interval_censored,
                                     nothing, upper, base.kind, data)
    _sb_lik_stan_exprs!(stmts, target, :interval_censored,
                        (native.name, target, upper_expr, native.args...))
end

# Distributions.jl uses scale `theta`; Stan uses inverse scale (rate) `beta`.
_sb_stan_dist_args(::Type{<:Exponential}, ::Tuple{}) = (1.0,)
_sb_stan_dist_args(::Type{<:Exponential}, args::Tuple{Any}) =
    (_sb_stan_reciprocal(args[1]),)
_sb_stan_dist_args(::Type{<:Gamma}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Gamma}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Gamma}, args::Tuple{Any,Any}) =
    (args[1], _sb_stan_reciprocal(args[2]))

_sb_stan_dist_args(::Type{<:Beta}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Beta}, args::Tuple{Any}) = (args[1], args[1])
_sb_stan_dist_args(::Type{<:Uniform}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:LogNormal}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:LogNormal}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Laplace}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:Laplace}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Logistic}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:Logistic}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Gumbel}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:Gumbel}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Frechet}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Frechet}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Rayleigh}, ::Tuple{}) = (1.0,)
_sb_stan_dist_args(::Type{<:SkewNormal}, ::Tuple{}) = (0.0, 1.0, 0.0)
_sb_stan_dist_args(::Type{<:SkewNormal}, args::Tuple{Any}) =
    (0.0, 1.0, args[1])

# Distributions.jl orders Pareto parameters as `(shape, scale)`, while Stan
# orders them as `(minimum, shape)`.
_sb_stan_dist_args(::Type{<:Pareto}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Pareto}, args::Tuple{Any}) = (1.0, args[1])
_sb_stan_dist_args(::Type{<:Pareto}, args::Tuple{Any,Any}) =
    (args[2], args[1])

# Erlang is an integer-shape Gamma in Distributions.jl and uses the same scale
# convention, so it shares Gamma's scale-to-rate translation.
_sb_stan_dist_args(::Type{<:Erlang}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Erlang}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Erlang}, args::Tuple{Any,Any}) =
    (args[1], _sb_stan_reciprocal(args[2]))

# Only the standard [0, 1] Arcsine constructor is a native Beta(1/2, 1/2).
# Shifted/scaled constructors need a Jacobian-aware custom distribution triad.
_sb_stan_dist_args(::Type{<:Arcsine}, ::Tuple{}) = (0.5, 0.5)
_sb_stan_dist_args(::Type{<:Arcsine}, args) = throw(ArgumentError(
    "sbimpl: `Arcsine` is supported only as the standard `Arcsine()` on " *
    "[0, 1]; got $(length(args)) positional arguments"))

# NormalCanon stores natural parameters `(eta, lambda)`, where
# `mu = eta / lambda` and `sigma = inv(sqrt(lambda))`.
_sb_stan_dist_args(::Type{<:NormalCanon}, ::Tuple{}) = (0.0, 1.0)
_sb_stan_dist_args(::Type{<:NormalCanon}, args::Tuple{Any,Any}) = (
    Expr(:call, Symbol("./"), args[1], args[2]),
    Expr(:call, :inv, Expr(:call, :sqrt, args[2])),
)

# Distributions.jl's asymmetric-Laplace special case keeps its own scale.
# Only an explicit literal p=1 is accepted: the general SEPD has no faithful
# native Stan analogue. All three Stan paths consume this one translation.
function _sb_stan_dist_args(
    ::Type{<:SkewedExponentialPower},
    args::Tuple{Any,Any,Any,Any},
)
    mu, sigma_sepd, p, alpha = args
    p isa Real && p == one(p) || throw(ArgumentError(
        "sbimpl: `SkewedExponentialPower` is supported only with the explicit " *
        "literal shape `p = 1`; got $(repr(p))"))
    one_minus_alpha = Expr(:call, :-, 1.0, alpha)
    stan_scale = Expr(:call, Symbol(".*"),
        Expr(:call, Symbol(".*"),
            Expr(:call, Symbol(".*"), 4.0, sigma_sepd), alpha),
        one_minus_alpha)
    (mu, stan_scale, alpha)
end
_sb_stan_dist_args(::Type{<:SkewedExponentialPower}, args) =
    throw(ArgumentError(
        "sbimpl: `SkewedExponentialPower` requires four explicit arguments " *
        "`(mu, sigma, 1, alpha)`; got $(length(args))"))

_sb_stan_dist_args(::Type{<:Weibull}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:Weibull}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:InverseGamma}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:InverseGamma}, args::Tuple{Any}) = (args[1], 1.0)
_sb_stan_dist_args(::Type{<:Bernoulli}, ::Tuple{}) = (0.5,)
_sb_stan_dist_args(::Type{<:BernoulliLogit}, ::Tuple{}) = (0.0,)
_sb_stan_dist_args(::Type{<:Binomial}, ::Tuple{}) = (1, 0.5)
_sb_stan_dist_args(::Type{<:Binomial}, args::Tuple{Any}) = (args[1], 0.5)
_sb_stan_dist_args(::Type{<:Poisson}, ::Tuple{}) = (1.0,)

_sb_stan_dist_args(::Type{<:VonMises}, args::Tuple{Any}) = (0.0, args[1])

# `InverseGaussian` is deliberately NOT in `_sb_stan_dist_name` (same reasoning
# as `VonMises` above it): the bespoke likelihood and prior methods normalize
# through here and emit the `brm_inverse_gaussian` custom density. The
# two-argument `(mu, lambda)` form already matches Stan's order and passes
# through the generic fallback unchanged.
_sb_stan_dist_args(::Type{<:InverseGaussian}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:InverseGaussian}, args::Tuple{Any}) = (args[1], 1.0)

# Distributions `Multinomial(n, p)` -> StanBlocks `multinomial(obs | probs, N)`:
# reorder to (probs, N) so the emitted `obs ~ multinomial(probs, N)` matches the
# builtin `multinomial_lpmf(obs, probs, N)`.
_sb_stan_dist_args(::Type{<:Multinomial}, args::Tuple{Any,Any}) = (args[2], args[1])
# The Dirichlet-multinomial shares the explicit-total convention: Julia's
# (N, alpha) becomes StanBlocks' (alpha, N), including predictive draws.
_sb_stan_dist_args(::Type{<:DirichletMultinomial}, args::Tuple{Any,Any}) =
    (args[2], args[1])

# Distributions.jl `NegativeBinomial(r, p)` counts failures before `r`
# successes.  Native Stan `neg_binomial(alpha, beta)` uses shape and inverse
# scale, with the exact translation alpha=r, beta=p/(1-p).
_sb_stan_dist_args(::Type{<:NegativeBinomial}, ::Tuple{}) = (1.0, 1.0)
_sb_stan_dist_args(::Type{<:NegativeBinomial}, args::Tuple{Any}) =
    (args[1], 1.0)
_sb_stan_dist_args(::Type{<:NegativeBinomial}, args::Tuple{Any,Any}) =
    (args[1], _sb_stan_success_odds(args[2]))

# Multinomial composition likelihood. `Multinomial(N, probs)` -> the `brm_multinomial`
# density (above), which dispatches on the Stan type of `probs`: `vector[K]` (shared
# simplex) or `matrix[nrow, K]` (per-row simplex, e.g. a scan carrier). Response `obs`
# is a per-row `int[nrow, K]` count matrix.
function _sb_lik_family!(stmts, target, ::Type{<:Multinomial}, args::Tuple{Any,Any}, data)
    N_expr = _sb_scalar_expr(args[1], data)
    probs_expr = _sb_scalar_expr(args[2], data)
    _sb_lik_stan_exprs!(stmts, target, :brm_multinomial, (probs_expr, N_expr))
end

# ---- generic MixtureModel likelihood -----------------------------------------
#
# `y ~ MixtureModel([D1(th1), ..., DK(thK)], weights)` with K admitted
# scalar components lowers to a generated ValueFamily triad (model density,
# pointwise log-likelihood, posterior-predictive RNG), following the
# `_sb_vector_prior_family` precedent: one fingerprinted `brm_mixture_<hash>`
# family per (component family identities and arities, discrete/continuous) shape,
# cached in `_SB_MIXTURE_CACHE`.
#
# Each row contributes `log_sum_exp(log(w_k) + component_lpdf)` — the
# vector `log_sum_exp` StanBlocks traces (its tracer has no binary overload),
# over one `terms::vector[K]` per row. The K weights are K per-row arguments
# like the component arguments, so a row-varying weight (a linear predictor)
# and a shared simplex lower the same way. Predictive draws select
# `categorical_rng` over the row's weights, then draw from that row's selected
# component. Component densities call the SAME `X_lpdf`/`X_lpmf`/`X_rng`
# functions the plain single-family path resolves, with the SAME
# ordinary likelihood parameterization translation, so a family that lowers
# plainly lowers identically as a mixture component.
#
# The contract is deliberately narrow (fail-closed, brms rule):
#
# - every component is scalar (`Univariate`). Different Julia families need
#   known full-real continuous support. Stan's bounded densities can throw
#   on out-of-support `y` where Distributions.jl returns `-Inf`, so mixed
#   supports are not admitted by merely removing the family-equality check.
# - ordinary custom @lpxf function families use registered scalar full-real
#   support and their own companions. Distribution types must be directly
#   Stan-mapped or use the existing NegativeBinomial2/BetaBinomial2 translation.
#   Other bespoke types and LocationScale are not admitted here.
# - `Uniform`/`Pareto` (parameter-dependent continuous support) and
#   `Categorical` (simplex, not scalar, parameters) are rejected.
# - Binomial-family components (`Binomial`, `BinomialLogit`, `BetaBinomial`,
#   `BetaBinomial2`) must share ONE identical trial-count expression: trial
#   counts are parameter-dependent support (`{0..N}`), and structurally
#   different counts could silently diverge on `reprocess`. Value-equal but
#   structurally different counts are rejected — share one column.
# - weights are a numeric vector summing to 1 (frozen as
#   `<target>_mixture_weights` data via `_sb_record_static!`), a length-K
#   numeric data column, a Dirichlet-backed simplex parameter, or a length-K
#   vector of model expressions (`[1 - w, w]`, scalar or per row). Expression
#   weights are not a simplex by construction, so their family checks every
#   row at run time and rejects weights that are negative or do not sum to 1.
#   Anything else is rejected.
#
# Every mixture response also emits `<target>_membership`, an `n x K` matrix
# whose row `i` holds the posterior probability that row `i` came from each
# component: `softmax` over the same `log(w_k) + component_lpdf` terms whose
# `log_sum_exp` is the row's density. It is computed after the likelihood and
# read by nothing, so StanBlocks places it in generated quantities.
#
# Scalar-vs-vector component arguments and weights need no Julia-side
# classification: every translated argument is wrapped in
# `brm_joint_mean_rows(arg, num_elements(y))` (real positions) or
# `brm_mixture_rows_int(arg, num_elements(y))` (trial-count positions), whose
# two-method dispatch broadcasts scalars and passes row vectors through —
# the `CategoricalLogit` emitter's established pattern.
_sb_mixture_int_positions(::Type{<:Binomial}) = (1,)
_sb_mixture_int_positions(::Type{<:BinomialLogit}) = (1,)
_sb_mixture_int_positions(::Type{<:BetaBinomial}) = (1,)
_sb_mixture_int_positions(::Type{<:BetaBinomial2}) = (1,)
_sb_mixture_int_positions(_) = ()

function _sb_mixture_stan_name(T::Type, target)
    T <: NegativeBinomial2 && return :neg_binomial_2
    T <: BetaBinomial2 && return :beta_binomial
    name = _sb_stan_dist_name(T)
    isnothing(name) && error(
        "sbimpl: `MixtureModel($target)` component `$T` has no Stan translation; " *
        "mixture components must be directly Stan-mapped scalar families")
    name === :categorical && error(
        "sbimpl: `MixtureModel($target)` component `Categorical` takes simplex " *
        "parameters, not per-observation scalars; categorical mixtures are not supported")
    (T <: Uniform || T <: Pareto) && error(
        "sbimpl: `MixtureModel($target)` component `$T` has parameter-dependent " *
        "support; mixtures over it are not yet supported")
    name
end

# A component's term for a row censored at `hi` from above: the log probability
# of a value at or above `hi`, i.e. the CCDF just below it, which for a
# discrete family is the CCDF at `hi - 1`.
_sb_mixture_upper_term(lccdf_term, discrete::Bool) =
    discrete ? (k, value) -> lccdf_term(k, Expr(:call, :-, value, 1)) : lccdf_term

function _sb_mixture_coerce_discrete!(data, target)
    response = data[target]
    response isa AbstractVector{<:Integer} && !(eltype(response) <: Bool) &&
        return response
    bad = findfirst(response) do value
        !(value isa Real && !(value isa Bool) && isfinite(value) && isinteger(value))
    end
    isnothing(bad) || error(
        "sbimpl: `MixtureModel($target)` discrete response must contain only " *
        "integer values, got $(repr(response[bad])) at row $bad")
    data[target] = Int.(response)
end

function _sb_mixture_check_weights(weights, K, target)
    length(weights) == K || error(
        "sbimpl: `MixtureModel($target)` has $K components but " *
        "$(length(weights)) weights")
    all(isfinite, weights) || error(
        "sbimpl: `MixtureModel($target)` weights must be finite")
    all(>=(0), weights) || error(
        "sbimpl: `MixtureModel($target)` weights must be nonnegative")
    total = sum(weights)
    isapprox(total, 1.0; atol=1e-8) || error(
        "sbimpl: `MixtureModel($target)` weights must sum to 1 (got $total)")
    nothing
end

# The K weights as K Stan expressions, each a scalar or one value per row, and
# whether the family must check each row's weights at run time (`checked`):
# only weights that are not a probability vector by construction need it.
_sb_mixture_indexed_weights(expr, K) = Any[Expr(:ref, expr, k) for k in 1:K]

# `vcat.(1 .- w, w)`: each row's list of weights, one expression per component,
# as the list `[1 - w, w]` of per-row values is.
_sb_stacked_weights(@nospecialize(weights)) = weights
function _sb_stacked_weights(weights::ExprColumn)
    f = getf(weights)
    f isa _BRMBroadcastCall && f.f === vcat && isempty(getkwargs(weights)) || return weights
    Any[getargs(weights)...]
end

function _sb_mixture_weights_exprs!(target, weights, K, data)
    weights = _sb_stacked_weights(weights)
    if weights isa Union{AbstractVector,Tuple} && all(w -> w isa Real, weights)
        _sb_mixture_check_weights(weights, K, target)
        key = Symbol(target, :_mixture_weights)
        haskey(data, key) && error(
            "sbimpl: reserved derived weights key `$key` collides with a model/data " *
            "column; rename that column")
        data[key] = Float64.(collect(weights))
        _sb_record_static!(data, key)
        return (; exprs=_sb_mixture_indexed_weights(key, K), checked=false)
    elseif weights isa Union{AbstractVector,Tuple}
        # `[1 - w, w]`: one model expression per component, each a scalar or a
        # per-row value (a linear predictor on its response scale).
        length(weights) == K || error(
            "sbimpl: `MixtureModel($target)` has $K components but " *
            "$(length(weights)) weights")
        for w in weights
            w isa Bool && error(
                "sbimpl: `MixtureModel($target)` weights must be numeric, got a Boolean")
            w isa Real && !(isfinite(w) && 0 <= w <= 1) && error(
                "sbimpl: `MixtureModel($target)` weight $w lies outside [0, 1]")
        end
        return (; exprs=Any[w isa Real ? Float64(w) : _sb_scalar_expr(w, data)
                            for w in weights], checked=true)
    elseif weights isa NamedColumn && parent(weights) isa DataColumn
        raw = parent(parent(weights))
        raw isa AbstractVector && all(w -> w isa Real, raw) || error(
            "sbimpl: `MixtureModel($target)` data weights `$(name(weights))` must " *
            "be a numeric vector")
        _sb_mixture_check_weights(raw, K, target)
        return (; exprs=_sb_mixture_indexed_weights(_sb_scalar_expr(weights, data), K),
                checked=false)
    elseif weights isa NamedColumn
        backing = parent(weights)
        declaration = backing isa ExprColumn && getf(backing) === (~) ? backing : nothing
        expr = _sb_mixture_indexed_weights(_sb_scalar_expr(weights, data), K)
        # A named model value that no `~` declares (an assignment) is a
        # weight vector the family checks; a sampled one must be a simplex.
        isnothing(declaration) && return (; exprs=expr, checked=true)
        rhs_e = _as_expr_column(getargs(declaration, 2)[2])
        getf(rhs_e) isa Type && getf(rhs_e) <: Dirichlet || error(
            "sbimpl: `MixtureModel($target)` weights `$(name(weights))` must be " *
            "a numeric vector, a `~ Dirichlet(...)` simplex parameter, or a " *
            "vector of weight expressions such as `[1 - $(name(weights)), " *
            "$(name(weights))]`")
        return (; exprs=expr, checked=false)
    end
    error(
        "sbimpl: `MixtureModel($target)` weights must be a numeric vector of " *
        "length $K, a simplex-valued model expression, or a vector of $K weight " *
        "expressions such as `[1 - w, w]`, got $(typeof(weights))")
end

function _sb_mixture_component_selector(component, call)
    call.name isa Symbol || return call.name
    constructor = getf(component)
    # The ordinary @lpxf observation route emits the family's name. Preserve
    # the original function here so two modules need not re-export it into a
    # common model scope just to compose their laws.
    constructor isa Function && call.name === nameof(constructor) && return constructor
    _sb_vector_prior_selector(call.name, parentmodule(constructor))
end

function _sb_mixture_family(stan_name::Symbol, n_args::Int, int_positions::Tuple,
                            K::Int, discrete::Bool; checked::Bool=false)
    component = (; family=something(_brm_stan_token(stan_name)), n_args, int_positions)
    _sb_mixture_family(ntuple(_ -> component, K), discrete; checked)
end


"""Membership function and component count of a BRM-generated mixture family, or `nothing`."""
_sb_mixture_membership(family) = nothing

"""The output carrying a mixture response's per-row component-membership probabilities."""
_brm_mixture_membership_name(target::Symbol) = Symbol(target, :_membership)

"""
The membership outputs an emitted model body assigns, as
`output => (; response, components)`, read off the generated membership
function each assignment calls.
"""
_sb_mixture_membership_outputs(_model) = Dict{Symbol,NamedTuple}()

# A model value named like a mixture response's membership output would bind
# that name twice, which StanBlocks refuses only with an internal assertion.
function _sb_check_mixture_membership_names(memberships, names)
    for (key, target) in memberships
        key in names && error(
            "sbimpl: `$key` is reserved for the component-membership probabilities " *
            "of the mixture response `$target`; rename the model value `$key`")
    end
end

function _sb_lik_family!(stmts, target, ::Type{<:MixtureModel}, args, data)
    length(args) == 2 || error(
        "sbimpl: `MixtureModel($target)` expects `(components, weights)`, got " *
        "$(length(args)) arguments")
    components, weights = args
    components isa AbstractVector || error(
        "sbimpl: `MixtureModel($target)` components must be a vector of " *
        "distribution calls, got $(typeof(components))")
    K = length(components)
    K >= 1 || error(
        "sbimpl: `MixtureModel($target)` needs at least one component")
    Ts = map(enumerate(components)) do (k, comp)
        comp isa ExprColumn || error(
            "sbimpl: `MixtureModel($target)` component $k must be a distribution " *
            "call, got $(typeof(comp))")
        T = getf(comp)
        # Shape first: a shape query subsumes the family check and stays
        # correct for families Julia's `<:` answers conservatively
        # (`LocationScale`'s dependent bounds fail `<: Distribution`, yet it
        # has a known shape and must reach the Stan-translation verdict).
        shape = _brm_mixture_component_shape(comp)
        isnothing(shape) && error(
            "sbimpl: `MixtureModel($target)` component $k must be a " *
            "scalar distribution family with a registered event shape, got `$T`")
        first(shape) === Distributions.Univariate || error(
            "sbimpl: `MixtureModel($target)` component $k (`$T`) is not scalar; " *
            "mixtures of vector responses are not supported")
        T
    end
    _brm_check_heterogeneous_mixture(components; prefix="sbimpl")
    T = first(Ts)
    foreach(T -> T isa Type && _sb_mixture_stan_name(T, target), Ts)
    response = get(data, target, nothing)
    response isa AbstractVector || error(
        "sbimpl: `MixtureModel($target)` expects an observed vector, got " *
        "$(typeof(response))")
    n_obs = length(response)
    discrete = last(_brm_mixture_component_shape(first(components))) === Distributions.Discrete
    if discrete
        if T <: Bernoulli || T <: BernoulliLogit
            _sb_coerce_bernoulli_response!(data, target, "MixtureModel")
        else
            _sb_mixture_coerce_discrete!(data, target)
            if T <: Binomial || T <: BinomialLogit ||
               T <: BetaBinomial || T <: BetaBinomial2
                lengths = map(comp -> length(getargs(comp)), components)
                valid = T <: Binomial ? all(<=(2), lengths) :
                    T <: BinomialLogit ? all(==(2), lengths) : all(==(3), lengths)
                valid || error(
                    "sbimpl: `MixtureModel($target)` `$T` components need " *
                    "explicit trial counts")
                foreach(components) do comp
                    raw = getargs(comp)
                    trial = isempty(raw) ? 1 : first(raw)
                    _brm_materialize_count_argument(
                        trial, n_obs, "MixtureModel trial count"; prefix="sbimpl")
                end
                data[target] = _brm_validate_binomial_response(
                    data[target], _brm_materialize_count_argument(
                        isempty(getargs(first(components))) ? 1 :
                            first(getargs(first(components))),
                        n_obs, "MixtureModel trial count"; prefix="sbimpl"),
                    target; prefix="sbimpl")
            else
                all(>=(0), data[target]) || error(
                    "sbimpl: `MixtureModel($target)` response must be nonnegative")
            end
        end
    else
        all(value -> value isa Real && !(value isa Bool), response) || error(
            "sbimpl: `MixtureModel($target)` continuous response must contain " *
            "only real values")
        response isa AbstractVector{<:AbstractFloat} ||
            (data[target] = Float64.(response))
    end
    weights_plan = _sb_mixture_weights_exprs!(target, weights, K, data)
    calls = map(enumerate(components)) do (k, comp)
        isempty(getkwargs(comp)) || error(
            "sbimpl: `MixtureModel($target)` component $k takes no constructor keywords")
        _sb_composed_stan_call!(stmts, target, (; distribution=comp), data)
    end
    translated = map(call -> Tuple(call.args), calls)
    descriptions = Tuple((; family=_sb_mixture_component_selector(comp, call),
                            n_args=length(call.args),
                            int_positions=_sb_mixture_int_positions(Tk))
        for (comp, call, Tk) in zip(components, calls, Ts))
    int_positions = _sb_mixture_int_positions(T)
    if !isempty(int_positions)
        trials = map(t -> t[first(int_positions)], translated)
        all(t -> isequal(t, first(trials)), trials) || error(
            "sbimpl: `MixtureModel($target)` `$T` components must share one " *
            "identical trial-count expression; value-equal but structurally " *
            "different counts could diverge on `reprocess` — share one column")
    end
    family = _sb_mixture_family(descriptions, discrete; checked=weights_plan.checked)
    rows = Expr(:call, :num_elements, target)
    actuals = Any[Expr(:call, :brm_joint_mean_rows, w, rows)
                  for w in weights_plan.exprs]
    for (description, t) in zip(descriptions, translated), (j, arg) in enumerate(t)
        arg isa Bool && error(
            "sbimpl: `MixtureModel($target)` component arguments must be numeric, " *
            "got a Boolean")
        if arg isa Integer && !(j in description.int_positions)
            arg = Float64(arg)
        end
        push!(actuals, j in description.int_positions ?
              Expr(:call, :brm_mixture_rows_int, arg, rows) :
              Expr(:call, :brm_joint_mean_rows, arg, rows))
    end
    push!(stmts, Expr(:call, :~, target, Expr(:call, family, actuals...)))
    key = _brm_mixture_membership_name(target)
    haskey(data, key) && error(
        "sbimpl: reserved mixture-membership output `$key` collides with a " *
        "model/data column; rename that column")
    push!(stmts, Expr(:(=), key,
        Expr(:call, _sb_mixture_membership(family).membership, target, actuals...)))
    push!(get!(() -> Pair{Symbol,Symbol}[], data, _SB_MIXTURE_MEMBERSHIPS_KEY),
          key => target)
    nothing
end

# `y ~ family_by(code, D1(…), …, DK(…))` (src/family_by.jl): each row is
# scored, drawn and bounded by the one law its code selects, through a
# generated family (`_sb_family_by_family`) whose arguments are the code and
# every law's arguments, row by row, as for a mixture. Its CDF companions let
# `weighted`, `censored`, `truncated` and `interval_censored` compose over it.
# A law may itself be `truncated` or `censored`: its bounds follow its arguments.
function _sb_lik_family!(stmts, target, ::typeof(family_by), args, data)
    length(args) >= 2 || error(
        "sbimpl: `$target ~ family_by(code, D1, D2, …)` takes a code and its laws")
    code = first(args)
    bounded = map(enumerate(args[2:end])) do (k, law)
        _sb_family_by_response_law(target, k, law)
    end
    components = map(law -> law.base, bounded)
    K = length(components)
    shapes = map(enumerate(components)) do (k, comp)
        isempty(getkwargs(comp)) || error(
            "sbimpl: law $k of `$target ~ family_by(…)` takes no constructor keywords")
        shape = _brm_mixture_component_shape(comp)
        isnothing(shape) || first(shape) === Distributions.Univariate || error(
            "sbimpl: law $k of `$target ~ family_by(…)` must be a scalar law")
        shape
    end
    allequal(shapes) && !isnothing(first(shapes)) || error(
        "sbimpl: the laws of `$target ~ family_by(…)` must share one value support " *
        "(all continuous or all discrete)")
    response = get(data, target, nothing)
    response isa AbstractVector || error(
        "sbimpl: `$target ~ family_by(…)` expects an observed vector, got $(typeof(response))")
    n_obs = length(response)
    value = _brm_data_value(code)
    value === nothing && error(
        "sbimpl: the `family_by` code of `$target` must be data or an expression over data only")
    _brm_family_by_check_code(target, value, K, value isa AbstractVector ? n_obs : nothing;
        prefix="sbimpl")
    source = code
    code = _sb_family_by_code!(data, target, source, value)
    # The codes of an expression over the data belong to the rows, so a replay
    # evaluates it on its own (a named column replays as itself).
    source isa ExprColumn && _sb_record_preproc!(data, code,
        PreprocEntry(:family_by_code, (; target, n_laws=K), source, false))
    discrete = last(first(shapes)) === Distributions.Discrete
    if discrete
        _sb_mixture_coerce_discrete!(data, target)
    else
        all(v -> v isa Real && !(v isa Bool), response) || error(
            "sbimpl: `$target ~ family_by(…)` continuous response must contain only real values")
        response isa AbstractVector{<:AbstractFloat} || (data[target] = Float64.(response))
    end
    foreach(enumerate(bounded)) do (k, law)
        _sb_check_family_by_response_bounds(target, k, law, value, discrete, data)
    end
    calls = map(comp -> _sb_composed_stan_call!(stmts, target, (; distribution=comp), data),
        components)
    calls = map(zip(calls, bounded)) do (call, law)
        bounds = (_sb_scalar_expr(b, data) for b in (law.lower, law.upper) if b !== nothing)
        (; call..., args=Any[call.args..., bounds...])
    end
    descriptions = map(zip(components, calls, bounded)) do (comp, call, law)
        n_bounds = count(!isnothing, (law.lower, law.upper))
        n_args = length(call.args) - n_bounds
        integers = _sb_mixture_int_positions(getf(comp))
        plain = (; family=_sb_mixture_component_selector(comp, call), n_args,
            int_positions=discrete ? (integers..., (n_args+1:n_args+n_bounds)...) : integers)
        n_bounds == 0 ? plain : (; plain..., evidence=(; law.kind,
            lower=law.lower !== nothing, upper=law.upper !== nothing))
    end
    family = _sb_family_by_family(Tuple(descriptions), discrete)
    rows = Expr(:call, :num_elements, target)
    actuals = Any[Expr(:call, brm_mixture_rows_int, code, rows)]
    for (description, call) in zip(descriptions, calls), (j, arg) in enumerate(call.args)
        arg isa Bool && error(
            "sbimpl: `$target ~ family_by(…)` law arguments must be numeric, got a Boolean")
        arg isa Integer && !(j in description.int_positions) && (arg = Float64(arg))
        push!(actuals, j in description.int_positions ?
              Expr(:call, :brm_mixture_rows_int, arg, rows) :
              Expr(:call, :brm_joint_mean_rows, arg, rows))
    end
    push!(stmts, Expr(:call, :~, target, Expr(:call, family, actuals...)))
    nothing
end

# A law of a response's `family_by`: its base law, and the bounds of a
# `truncated` or `censored` one without their open sides.
function _sb_family_by_response_law(target, k, law)
    prefix = "sbimpl: law $k of `$target ~ family_by(…)`"
    law isa ExprColumn || error("$prefix must be a distribution call")
    getf(law) in (truncated, censored) || return (; base=law, kind=:plain,
        lower=nothing, upper=nothing)
    plan = _brm_response_modifier_plan(law; prefix)
    plan.base isa ExprColumn && !(getf(plan.base) in (truncated, censored)) || error(
        "$prefix: `$(plan.kind)` takes one unbounded distribution call and its bounds")
    lower, upper = _sb_open_bounds(plan.lower, plan.upper)
    (; plan.base, plan.kind, lower, upper)
end

# A bound around a `family_by` reads each law's CDF. A censored law has point
# masses at its limits, where `P(Y > y)` and `P(Y >= y)` differ, which the
# continuous wrappers do not tell apart.
# A law whose sides are all open is its base law here, as everywhere.
_sb_check_family_by_outer_bound(wrapper, target, base) = nothing
function _sb_check_family_by_outer_bound(wrapper, target, base::ExprColumn{typeof(family_by)})
    for (k, component) in enumerate(getargs(base)[2:end])
        law = _sb_family_by_response_law(target, k, component)
        law.kind === :censored && !(law.lower === law.upper === nothing) &&
            _sb_family_by_outer_bound_error(wrapper, k)
    end
end
_sb_family_by_outer_bound_error(wrapper, k) = error(
    "sbimpl: `$wrapper` around a `family_by` reads the CDF of every law, and law " *
    "$k is `censored`; give that law all of its bounds, or leave it unbounded")

# The rows law `k` scores, and its bounds on them.
_sb_family_by_law_rows(k, code, n) = code isa AbstractVector ? findall(==(k), code) :
    code == k ? collect(1:n) : Int[]
_sb_family_by_law_bound(::Nothing, rows, data) = nothing
function _sb_family_by_law_bound(bound, rows, data)
    value = _sb_bound_data(bound, data)
    value isa AbstractVector ? value[rows] : value
end

# The types and lengths of law `k`'s bounds are checked as a whole response's are:
# the program reads every row of a bound column. Their order is checked on the
# rows of the law, so not at all for a law without rows, which is never evaluated.
# What those rows observe is `_sb_check_family_by_evidence`'s to check.
function _sb_check_family_by_response_bounds(target, k, law, code, discrete, data)
    law.lower === nothing && law.upper === nothing && return
    _sb_validate_bounds(law.kind, target, law.lower, law.upper, data; check_order=false)
    unobserved = Dict{Symbol,Any}()
    _sb_validate_composed_support(law.kind, target, law.lower, law.upper,
        discrete ? :discrete : :continuous, unobserved)
    rows = _sb_family_by_law_rows(k, code, length(data[target]))
    isempty(rows) && return
    lower, upper = (_sb_family_by_law_bound(b, rows, data) for b in (law.lower, law.upper))
    _sb_validate_bounds(law.kind, target, lower, upper, unobserved)
end

# Each row of a `family_by` response must be possible under its own law's bounds.
# A row observes an exact value, unless an outer wrapper makes it an event: at a
# limit of `censored` the event `Y <= lower` or `Y >= upper`, and under
# `interval_censored` the event `y < Y <= upper`. An event need only meet the
# law's bounds: the interval (0.2, 1.1] is evidence on a law bounded below by 0.5.
_sb_check_family_by_evidence(target, base, data; kwargs...) = nothing
function _sb_check_family_by_evidence(target, base::ExprColumn{typeof(family_by)}, data;
        wrapper=nothing, lower=nothing, upper=nothing)
    y = get(data, target, nothing)
    y isa AbstractVector || return
    code = _brm_data_value(first(getargs(base)))
    discrete = eltype(y) <: Integer
    at(bound::AbstractVector, i) = bound[i]
    at(bound, i) = bound
    outer_lower, outer_upper = (b === nothing ? nothing : _sb_bound_data(b, data)
        for b in (lower, upper))
    for (k, component) in enumerate(getargs(base)[2:end])
        law = _sb_family_by_response_law(target, k, component)
        law.lower === nothing && law.upper === nothing && continue
        rows = _sb_family_by_law_rows(k, code, length(y))
        los, his = (_sb_family_by_law_bound(b, rows, data) for b in (law.lower, law.upper))
        for (j, i) in enumerate(rows)
            lo, hi = something(at(los, j), -Inf), something(at(his, j), Inf)
            L, U = at(outer_lower, i), at(outer_upper, i)
            # Whether the law has mass at or below `x`, and at or above it.
            below(x) = discrete ? x >= lo : x > lo
            above(x) = discrete ? x <= hi : x < hi
            if wrapper === :interval_censored
                below(U) && y[i] < hi || _sb_family_by_impossible_event(target, i, k, law,
                    "the interval ($(y[i]), $U]")
            elseif wrapper === :censored && (y[i] == L || y[i] == U)
                y[i] == L && below(L) || y[i] == U && above(U) ||
                    _sb_family_by_impossible_event(target, i, k, law,
                        y[i] == L ? "a value up to $L" : "a value from $U")
            else
                lo <= y[i] <= hi || error("sbimpl: `$(law.kind)` law $k of " *
                    "`$target ~ family_by(…)`: response `$target` contains values " *
                    "outside its bounds, the first in row $i")
            end
        end
    end
end
_sb_family_by_impossible_event(target, i, k, law, event) = error(
    "sbimpl: row $i of `$target` observes $event, which has probability zero under its " *
    "`$(law.kind)` law $k of `family_by`")

# Default: look up the Stan name from the table and emit
# `target ~ <stan-name>(<lowered-args>...)` via `_sb_lik_stan!`. Families
# that need bespoke handling (custom args, side effects, mangled
# arities) override on a more-specific signature -- see OrderedLogistic
# above.
_sb_lik_family!(stmts, target, ::Type{D}, args, data) where {D <: Distribution} =
    _sb_emit_distribution_likelihood!(stmts, target, D, args, data)
function _sb_emit_distribution_likelihood!(stmts, target, constructor, args, data)
    positional = map(value -> _sb_scalar_expr(value, data), args)
    rhs = _sb_stan_distribution_call(constructor, positional, (;))
    push!(stmts, Expr(:call, :~, target, rhs))
end

# A non-distribution family reaching this fallback is a StanBlocks `@lpxf` custom
# log-density — a whole-series marginal-likelihood family (a Kalman / EKF filter,
# a user `@lpxf foo_lpdf`, …), which is itself a valid Stan sampling distribution.
# Emit `target ~ fam(args...)` straight through and let StanBlocks lower the
# density plus its `_gen` / `_likelihood` generated-quantity twins — or raise its
# own clear "missing `lpxf_expr`" error for a non-family. Distribution families
# dispatch to the `::Type{D}` method above and never reach here.
_sb_lik_family!(stmts, target, fam, args, data) =
    _sb_lik_stan_exprs!(stmts, target, nameof(fam),
                        map(a -> _sb_scalar_expr(a, data), args))


# ---- scalar-expression reducer (unwraps NamedColumn references etc.) --------

_sb_scalar_expr(x::Symbol, _) = x
_sb_scalar_expr(x::Real, _) = x
# The whole dimension of an index, `state[:, 1]`.
_sb_scalar_expr(::Colon, _) = :(:)
# @brm evaluates vector literals into ordinary Julia containers. Restore the
# literal AST recursively so model references keep their Stan dependencies and
# data leaves use the same registration path as any other expression argument.
_sb_scalar_expr(x::AbstractVector, data) =
    _sb_list(x, (_sb_scalar_expr(value, data) for value in x))
# Stan's `[a, b]` holds numbers: it is one vector with a number in each place.
# Julia's list of arrays has no Stan expression, so a model that computes with
# one is refused here, when it is built.
function _sb_list(x::AbstractVector, entries)
    any(value -> !isempty(something(_brm_entry_shape(value), ())), x) &&
        throw(_sb_array_list_error(sprint(_show_bare, x)))
    Expr(:vect, entries...)
end
# A list of arrays, `list` as written, in a model-scope value or a `@plate`
# cell (`_sb_cell_value`).
_sb_array_list_error(list::AbstractString) = ArgumentError(
    "SBBRMI: `$list` is a list of whole arrays, and a list in " *
    "Stan code holds one number in each place. Write the value it is used for " *
    "without the list, such as `vcat(a, b)` for `reduce(vcat, [a, b])` and " *
    "`a .+ b` for `sum([a, b])`, and put the weights of a mixture in its law, " *
    "`MixtureModel(laws, [1 - w, w])`. `RKBRMI` runs the list as written.")
_sb_scalar_expr(x::NamedColumn, data) = begin
    _record_scalar_data!(data, name(x), parent(x))
    _sb_stored_name(x)
end
# A name can hold true/false values that Stan stores as numbers. The data have their type.
_sb_stored_name(x::NamedColumn) =
    parent(x) isa DataColumn ? name(x) : _sb_flag_read(name(x), _sb_flags(x))
_record_scalar_data!(data, sym, d::DataColumn) = (data[sym] = parent(d); nothing)
_record_scalar_data!(args...) = nothing
function _sb_scalar_expr(x::ExprColumn{<:_BRMBroadcastCall}, data)
    _brm_is_cell_call(getf(x)) && return _sb_cell_call(x, data,
        arg -> _sb_scalar_expr(arg, data), call -> _sb_scalar_expr(call, data))
    logic = _sb_flag_arithmetic(x)
    logic === nothing || return _sb_scalar_expr(logic, data)
    complement = isempty(getkwargs(x)) ?
        _sb_logistic_complement(getf(x), getargs(x), data) : nothing
    complement === nothing || return complement
    _sb_check_dotted_entries(x)
    _sb_prior_call(getf(x), map(a -> _sb_scalar_expr(a, data), getargs(x)),
        map(a -> _sb_scalar_expr(a, data), getkwargs(x)))
end
function _sb_scalar_expr(x::ExprColumn{F}, data) where {F<:Union{_BRMMatrixProduct,_BRMRowScale}}
    matrix, vector = getargs(x)
    left = _sb_scalar_expr(matrix, data)
    right = _sb_scalar_expr(vector, data)
    # Stan represents integer matrices as two-dimensional integer arrays.
    # Share the real-valued input used by numeric matrix predictor terms.
    if matrix isa NamedColumn && parent(matrix) isa DataColumn &&
            parent(parent(matrix)) isa AbstractMatrix{<:Integer}
        left = _sb_real_matrix_input!(data, name(matrix), size(parent(parent(matrix)), 2))
    end
    _sb_julia_stan_call(getf(x), (left, right))
end
# One index on a matrix counts its entries by column in Julia and names a row in
# Stan. Only StanBlocks knows the shape of a model value, so `brm_linear_read`
# chooses. A data vector keeps Stan's plain index.
function _sb_index_read(@nospecialize(x::ExprColumn), object, indices)
    read = length(indices) == 1 && !_sb_is_data_vector(first(getargs(x))) ?
        Expr(:call, brm_linear_read, object, filter(!=(:(:)), collect(Any, indices))...) :
        Expr(:ref, object, _sb_axis_indices(object, indices)...)
    _sb_flag_read(read, _sb_flags(x))
end
# Beside another index Stan reads a true/false vector as the positions 0 and 1, so
# `brm_axis_index` asks for its true ones. StanBlocks knows which index is one.
_sb_axis_indices(object, indices) = length(indices) == 1 ? indices :
    Any[_sb_may_be_mask(index) ? Expr(:call, brm_axis_index, object, index, d) : index
        for (d, index) in enumerate(indices)]
_sb_may_be_mask(index) = index isa Symbol && index !== :(:) ||
    index isa Expr && index.head !== :brm_plate_index && !Meta.isexpr(index, :vect) &&
        !(Meta.isexpr(index, :call) && first(index.args) in (:(:), :+, :-, :*))
_sb_is_data_vector(@nospecialize(_x)) = false
_sb_is_data_vector(x::NamedColumn) =
    parent(x) isa DataColumn && parent(parent(x)) isa AbstractVector
# The Julia syntax pass separates whole-array calls and matrix products.
# Only scalar scaling and explicit entrywise products reach the elementwise
# multiply below. In particular `v * w` for two vectors fails at model build.
_sb_scalar_expr(x::ExprColumn, data) = begin
    # A plate output reads one value per cell (`sb_plate_outputs.jl`).
    read = _sb_plate_output_read(x, data)
    read === nothing || return read
    logic = _sb_flag_arithmetic(x)
    logic === nothing || return _sb_scalar_expr(logic, data)
    f = getf(x)
    # Body-level `state.field` / `state[i]` on a model value (macro.jl getproperty /
    # getindex) render as Stan `.` / `[` so a `@deffun` struct/array return can be
    # consumed directly — `state = scan(...); y ~ f(state.population_total)`.
    if f === getproperty
        obj, field = getargs(x)      # field is a QuoteNode(:name)
        # A component's returned field reads its private label.
        read = _brm_component_field_read(x)
        object = _sb_scalar_expr(obj, data)
        isnothing(read) && return Expr(:., object, field)
        return _sb_component_field_expr(object, _brm_component_fields(read.component), read.result)
    elseif f === getindex
        return _sb_getindex_expr(x, arg -> _sb_scalar_expr(arg, data))
    end
    # `1 - p` over a probability that is the logistic of `x` is `inv_logit(-x)`.
    if isempty(getkwargs(x))
        complement = _sb_logistic_complement(f, getargs(x), data)
        complement === nothing || return complement
    end
    args = Any[_sb_scalar_expr(a, data) for a in getargs(x)]
    # Where BRM does not know what the cells hold, Stan's types do: a Julia
    # function of a whole output needs a number in each (`_brm_stan_check_whole`).
    if _brm_is_julia_library(f) && isnothing(_brm_entrywise_callable(f))
        for (i, arg) in enumerate(getargs(x))
            cells = _sb_plate_output_cells(arg, data)
            isnothing(cells) || (args[i] = Expr(:call, brm_plate_scalars,
                _sb_read_operands(cells, arg -> _sb_scalar_expr(arg, data))...))
        end
    end
    # A Julia callable Stan spells differently (`vcat` -> nested `append_row`,
    # `cumsum` -> `cumulative_sum`, ...) takes the kernel cells' spelling.
    if isempty(getkwargs(x))
        statistic = _sb_distribution_statistic(f, args, nothing)
        statistic === nothing || return statistic
        stan = _sb_julia_stan_call(f, args)
        stan === nothing || return stan
    end
    # A dotted `+`, `-` or `^` is Julia's broadcast and keeps its dot, so a
    # matrix and a vector meet as Julia's broadcast does (StanBlocks 0.2.101
    # repeats the singleton axis); `*` and `/` are elementwise either way.
    _brm_is_dotted(x) && f in _SB_COMPARISONS && return _sb_dotted_comparison(f, args...)
    op = _brm_is_dotted(x) && length(args) == 2 && f in (+, -, ^) ?
             Symbol(".", nameof(f)) :
         f === (*) ? Symbol(".*") :
         f === (/) ? Symbol("./") :
         f
    # Julia parses a flat product as one variadic call. StanBlocks' dotted
    # arithmetic is binary, so retain the original operand order in a left fold.
    if f === (*) && isempty(getkwargs(x)) && length(args) > 2
        return foldl((left, right) -> Expr(:call, op, left, right), args)
    end
    call = Expr(:call, op, args...)
    isempty(getkwargs(x)) || insert!(call.args, 2,
        Expr(:parameters, (Expr(:kw, key, _sb_scalar_expr(value, data))
                           for (key, value) in pairs(getkwargs(x)))...))
    call
end
# A lambda handed to a higher-order `@deffun` or custom family -- written inline,
# or as a trailing `do` block, which `@brm` folds in as the FIRST positional
# argument (macro.jl `_x`) -- is passed through verbatim: StanBlocks resolves a
# closure at trace time and inlines it, and the body may read model parameters.
# Its free references to data columns were already registered as shared data by
# the macro (`capturedata`), the same path a `kernel(...)` cell body uses.
_sb_scalar_expr(x::Expr, _) = Meta.isexpr(x, :->) ? x :
    error("sbimpl: cannot lift to Stan expression: $(typeof(x)): $x")
# `@brm` captures that lambda with its lexical module (macro.jl `_BRMInlineBody`);
# StanBlocks traces the lambda itself.
_sb_scalar_expr(x::_BRMInlineBody, data) = _sb_scalar_expr(_brm_inline_expr(x), data)
_sb_scalar_expr(x, _) = error("sbimpl: cannot lift to Stan expression: $(typeof(x)): $x")
