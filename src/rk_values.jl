# Ordinary model values beside regression formulas. Regression geometry and
# priors use the same planner/emitter as the GLM route; calls cross as values,
# with their exact callable captured in the program's local bindings.
const _RK_LEGACY_COLLECTION_REPLAY = gensym(:legacy_collection_replay)
_rk_legacy_collection_replay() =
    get(task_local_storage(), _RK_LEGACY_COLLECTION_REPLAY, false)::Bool

# An expression in a component's prior (`LogNormal(log(g), 1)`) formerly held the
# number of a scalar data input `g` instead of reading it. A fit saved then is
# the same model: the replay writes such priors that way again to compare the
# saved program (`_rk_checked_fitted_state`).
const _RK_NUMBER_COMPONENT_INPUTS = gensym(:number_component_inputs)
_rk_number_component_inputs() =
    get(task_local_storage(), _RK_NUMBER_COMPONENT_INPUTS, false)::Bool
# A component's `constant(...)` writes the number of a scalar input it reads
# into the program. A collection whose members' numbers differ reads them as data
# instead (`_rk_constant_fit_input!`), so its members share one program
# (`_rk_prepare_cell_component!`). Every program BRM wrote before keeps its text
# and so its checkpoint identities.
const _RK_COMPONENT_CONSTANTS_AS_DATA = gensym(:component_constants_as_data)
_rk_component_constants_as_data() =
    get(task_local_storage(), _RK_COMPONENT_CONSTANTS_AS_DATA, false)::Bool
# Thrown in that spelling only: the members' numbers differ, so it cannot write
# the design, and no fit saved in it is this model's.
struct _RKMembersDiffer <: Exception end

struct _RKValuePlan
    regression::_RKStructuralPlan
    assignments::Tuple
    observations::Tuple
    columns::Dict{Symbol,Any}
    completions::Tuple
    # A tuple's type belongs to one model. Building the plan is not compiled for
    # it, and nothing loops over it with its type (`_brm_statements`).
    _RKValuePlan(regression, @nospecialize(assignments::Tuple),
        @nospecialize(observations::Tuple), columns, @nospecialize(completions::Tuple)) =
        new(regression, assignments, observations, columns, completions)
end

_RKValuePlan(regression, @nospecialize(assignments::Tuple),
    @nospecialize(observations::Tuple), columns) =
    _RKValuePlan(regression, assignments, observations, columns, ())
_rk_regression(plan::_RKValuePlan) = plan.regression
_rk_extent_bindings(plan::_RKValuePlan) = _rk_extent_bindings(plan.regression)
_rk_input_bindings(plan::_RKValuePlan) = _rk_input_bindings(plan.regression)
_rk_generated_input_entries(plan::_RKValuePlan) = _rk_generated_input_entries(plan.regression)

# Keep the names in saved programs. RKPPL recognises these functions by
# identity and scores a Bernoulli or Binomial from the linear predictor
# even when the inverse link rounds to 0 or 1.
const brm_invprobit = StatsFuns.normcdf
const brm_invcloglog = LogExpFunctions.cexpexp

# Only for comparing a saved program or checkpoint that captured the
# inverse link as a Julia function.
const _RK_LEGACY_LOGIT_BINDING = gensym(:legacy_logit_binding)
_rk_legacy_logit_binding() = get(task_local_storage(), _RK_LEGACY_LOGIT_BINDING, false)::Bool
_rk_with_legacy_logit(f) = task_local_storage(f, _RK_LEGACY_LOGIT_BINDING, true)

function _rk_value_link!(bindings, link, lhs, taken)
    link === :identity && return lhs
    if link === :logit
        # A bare head selects RKPPL's primitive and reserves its spelling
        # in _rk_name_callable_bindings. A data column or model value of
        # that name shadows the primitive, so keep a fresh binding there.
        head = :logistic in taken || _rk_legacy_logit_binding() ?
            _rk_value_callee!(bindings, logistic, taken) : :logistic
        return _rk_ast_dotted(head, lhs)
    end
    head = link === :log ? :exp : link === :probit ? :brm_invprobit :
        link === :cloglog ? :brm_invcloglog : link === :atanh ? :tanh :
        error("RK backend: unknown link `$link`")
    _rk_ast_dotted(head, lhs)
end

# A grouping's level positions are `brm_level_indices` (`src/rk_statistical.jl`).
_rk_value_dummy(values, level) = Float64.(isequal.(values, level))

# Native prior source spells declaration bounds as a support restriction,
# preserving the original family kernel. Mathematical truncation keeps its
# own normalized wrapper. This also applies when a prior addresses a log
# hyper-intercept rather than a shared positive scale.
_rk_ast_prior_family(prepared, bindings, taken) =
    _rk_value_expr!(bindings, prepared, taken)
_rk_ast_prior_family(prepared::_BRMPreparedExpr, bindings, taken) =
    _rk_ast_prior_family(prepared.callable, prepared, bindings, taken)
_rk_ast_prior_family(_callable, prepared, bindings, taken) =
    _rk_value_expr!(bindings, prepared, taken)
function _rk_ast_prior_family(::Type{LocationScale}, prepared, bindings, taken)
    # Addressed priors use the same Julia-to-RKPPL family translation as
    # declared scalars, including beneath a support or truncation wrapper.
    family, args, _ = _rk_locationscale_studentt(prepared, :term)
    Expr(:call, family, map(arg -> _rk_value_expr!(bindings, arg, taken), args)...)
end

function _rk_ast_declared_prior(prior, bindings, taken)
    prepared = _brm_prepare_expr(prior)
    prepared.callable === truncated &&
        return _rk_ast_truncated_prior(prepared, bindings, taken)
    _rk_declaration_bounded(prepared) ||
        return _rk_ast_prior_family(prepared, bindings, taken)
    _rk_ast_restricted_prior(prepared, bindings, taken)
end

_rk_declaration_bounded(prepared) =
    any(key -> key in (:lower, :upper), keys(prepared.kwargs))

# `Family(args...; lower, upper)`: the family kernel restricted to the declared
# bounds. A scale (`floor = 0.0`) intersects its lower bound with the positive
# support, as SBBRMI's scale vectors do (`_sb_vector_prior_parts`).
function _rk_ast_restricted_prior(prepared, bindings, taken; floor=nothing)
    base = _BRMPreparedExpr(prepared.callable, prepared.args,
        (; (key => value for (key, value) in pairs(prepared.kwargs)
            if !(key in (:lower, :upper)))...))
    lower = get(prepared.kwargs, :lower, something(floor, -Inf))
    floor === nothing || (lower = lower isa Real ?
        max(floor, Float64(lower)) : _BRMPreparedExpr(max, (floor, lower), (;)))
    lower = _rk_value_expr!(bindings, lower, taken)
    upper = _rk_value_expr!(bindings, get(prepared.kwargs, :upper, Inf), taken)
    Expr(:call, :restricted, _rk_ast_prior_family(base, bindings, taken), lower, upper)
end

function _rk_ast_truncated_prior(prepared, bindings, taken)
    all(key -> key in (:lower, :upper), keys(prepared.kwargs)) || error(
        "RK backend: a truncated prior accepts only lower/upper bounds")
    args = prepared.args
    if length(args) == 1
        lower = get(prepared.kwargs, :lower, -Inf)
        upper = get(prepared.kwargs, :upper, Inf)
    elseif length(args) == 3 && isempty(prepared.kwargs)
        lower, upper = args[2:3]
    else
        error("RK backend: a truncated prior needs a base law and lower/upper bounds")
    end
    lower === nothing && (lower = -Inf)
    upper === nothing && (upper = Inf)
    Expr(:call, :truncated,
        _rk_ast_prior_family(first(args), bindings, taken),
        _rk_value_expr!(bindings, lower, taken),
        _rk_value_expr!(bindings, upper, taken))
end

# A Uniform scale law whose lower end is nonnegative needs no restriction; the
# HSGP validity floor (`length_scale_floor`) is one.
_rk_nonnegative_lower(x::Real) = x >= 0
_rk_nonnegative_lower(::_BRMLengthScaleFloor) = true
_rk_nonnegative_lower(_x) = false

# A known scale (`sd(...) = value`) is its constant value, and so is a term's
# own known scale or length scale (`sd(lp, hsgp(x)) = value`).
_rk_ast_positive_prior(prior::_BRMKnownScale, _bindings, _taken; default=:HalfNormal) =
    prior.value
_rk_ast_positive_prior(prior::_BRMKnownTermValue{<:Real}, _bindings, _taken;
                       default=:HalfNormal) = prior.value
# A scale or length scale set to an expression over model values
# (`sd(lp, hsgp(x)) = sqrt(log1pexp(s))`) is that value.
_rk_ast_positive_prior(prior::_BRMDerivedTermValue, bindings, taken; default=:HalfNormal) =
    _rk_ast_param_law(prior, bindings, taken)
function _rk_ast_positive_prior(prior, bindings, taken; default=:HalfNormal)
    prior === nothing && return default === :LogNormal ?
        Expr(:call, :LogNormal, 0, 1) :
        Expr(:call, :restricted, Expr(:call, :Normal, 0, 1), 0.0, Inf)
    prepared = _brm_prepare_expr(prior)
    prepared.callable === truncated &&
        return _rk_ast_truncated_prior(prepared, bindings, taken)
    _rk_declaration_bounded(prepared) &&
        return _rk_ast_restricted_prior(prepared, bindings, taken; floor=0.0)
    expression = _rk_ast_prior_family(prepared, bindings, taken)
    family = nameof(getf(prior))
    family in (:Exponential, :Gamma, :InverseGamma, :LogNormal, :Weibull,
        :Chi, :Chisq, :HalfNormal, :HalfCauchy, :truncated) && return expression
    family === :Uniform && _rk_nonnegative_lower(first(prepared.args)) &&
        return expression
    # A BRM scale declaration constrains support without renormalizing its
    # authored family. Explicit `truncated` above retains its own normalizer.
    Expr(:call, :restricted, expression, 0.0, Inf)
end

# One varying-effect block, as StanBlocks' `ranef_*_draws` submodels: the
# scales (unless an R2D2 budget derives them and passes them in), standard
# innovations and correlation factor, returning the levels x K draws.
# `scale_priors` is one shared law or a vector of per-margin laws.
function _rk_ast_varying_draws!(definitions, taken, K, eta, rows;
        group=nothing, scale_priors=nothing, scales=nothing, coordinates=nothing,
        coordinate_record=nothing, scope=nothing)
    block = _rk_block_body(rows, scale_priors)
    axis = group === nothing ? rows :
        Expr(:call, :levels, _rk_block_argument!(block, :g, group))
    index = Expr(:call, :(:), 1, K)
    sd = scales === nothing ? _rk_block_local!(block, :sd) :
        _rk_block_argument!(block, :sd, scales)
    parts = nothing
    if scale_priors isa AbstractVector
        parts = [_rk_block_local!(block, string(sd, "_", j)) for j in eachindex(scale_priors)]
        for (part, prior) in zip(parts, scale_priors)
            push!(block.statements, Expr(:call, :~, part, prior))
        end
        push!(block.statements, Expr(:(=), sd, Expr(:vect, parts...)))
    elseif scale_priors !== nothing
        push!(block.statements, Expr(:call, :.~, Expr(:ref, sd, index),
            _rk_ast_dotted(scale_priors.args[1], scale_priors.args[2:end]...)))
    end
    z = _rk_block_local!(block, :z)
    push!(block.statements, Expr(:call, :.~, Expr(:ref, z, axis, index),
        _rk_ast_dotted(:Normal, 0, 1)))
    L = nothing
    value = if K == 1
        Expr(:call, :.*, z, Expr(:ref, sd, 1))
    else
        L = _rk_block_local!(block, :L)
        push!(block.statements, Expr(:call, :~, L, Expr(:call, :LKJCholesky, K, eta)))
        Expr(:call, :*, z, Expr(:call, :transpose, Expr(:call, :.*, sd, L)))
    end
    if coordinate_record !== nothing
        path(local_name) = Symbol(scope, ".", local_name)
        _rk_coordinate_record!(coordinates, (; coordinate_record...,
            scale=path(sd), scales=parts === nothing ? nothing : Tuple(path.(parts)),
            z=path(z), L=L === nothing ? nothing : path(L)))
    end
    base = K == 1 ? "brm_varying_draws" : "brm_correlated_draws"
    source = scales === nothing ? "drawn from their priors" : "an R2D2 budget's share, an input"
    doc = @_rk_definition_doc """
        Group-level draws$(K > 1 ? " of `$K` correlated margins" : ""), non-centered.

        From the scales `$sd` ($source)$(K > 1 ? ", the Cholesky factor `$L ~ LKJCholesky($K, eta)`" : "")
        and standardized draws `$z ~ Normal(0, 1)`, returns $(K > 1 ? "`$z * transpose($sd .* $L)`" :
            "`$z .* $sd[1]`"), one row per level."""
    _rk_ast_block_call!(definitions, taken, scales === nothing ? base : base * "_r2d2",
        block, value; doc)
end

# One positive scale law per margin of a bucket. Stan's ordinary unnamed
# intercept and multi-membership intercept families sample
# log_scale ~ Normal(0,1). Shared-ID, slope and stratified families keep their
# half-normal scale default.
function _rk_ast_bucket_scale_priors(bucket, bindings, taken)
    priors = bucket.sd_priors
    all(isequal(first(priors)), priors) || return [
        _rk_ast_positive_prior(prior, bindings, taken) for prior in priors]
    default = bucket.kind === :intercept1 ? :LogNormal : :HalfNormal
    fill(_rk_ast_positive_prior(first(priors), bindings, taken; default),
         length(bucket.margins))
end

# The degrees of freedom of a Student-t bucket as an RK value: a numeric
# constant, or the graph value of the declared scalar it names.
_rk_ast_student_t_nu(::Nothing, _bindings, _taken) = nothing
_rk_ast_student_t_nu(dist::_BRMRanefStudentT, bindings, taken) =
    dist.nu isa Real ? dist.nu :
        _rk_value_expr!(bindings, _brm_prepare_expr(dist.nu), taken)

# What a block's `tau` reads for a margin: a known scale's input, or its law.
_rk_known_scale_read(prior::_BRMKnownScale, law) =
    prior.input === nothing ? law : prior.input
_rk_known_scale_read(_prior, law) = law

# The value a block's correlation prior reads (`_RKRanefBucket.eta_input`).
_rk_bucket_eta(bucket) = something(bucket.eta_input, bucket.lkj_eta)

function _rk_ast_value_bucket(definitions, bucket, draws, effects, taken, bindings;
        level_indices, level_sources=Dict{Symbol,Symbol}(), predictors=(),
        population_priors=Dict(), coordinates=nothing, columns=(;), collection_cell=false,
        laws=nothing, completed=nothing, r2d2s=Dict(), fitted=nothing, fit_sources=Dict())
    grouping = bucket.grouping
    K = length(bucket.margins)
    group = first(grouping.columns)
    stmts = Expr[]
    add_extent(a, b) = a == 0 ? b : b == 0 ? a :
        a isa Int && b isa Int ? a + b : Expr(:call, :+, a, b)
    offsets = Dict{Symbol,Any}()
    positions = Any[]
    member_inputs = Dict{Symbol,Symbol}()
    dimension = 0
    # Coordinates follow margin order, which need not keep one predictor's
    # repeated explicit-ID declarations contiguous. Dynamic member columns
    # contribute their bound extent at their own position in that order.
    for margin in bucket.margins
        target, recipe = margin.predictor, margin.z
        codes = get(columns, recipe.column, nothing)
        push!(positions, add_extent(dimension, 1))
        width = 1
        if codes isa _BRMMemberCodes
            # The static plan has one margin per current member, while the
            # emitted block binds their full dynamic extent only once.
            if haskey(member_inputs, target)
                width = 0
            else
                offsets[target] = dimension
                member_inputs[target] = recipe.column
                width = Expr(:call, :length, codes.extent)
            end
        end
        dimension = add_extent(dimension, width)
    end
    if grouping.form === :mm
        group = _rk_ast_fresh_name(string(draws, "_groups"), taken)
        push!(stmts, Expr(:(=), group, Expr(:call, :vcat, grouping.columns...)))
    end
    # A plain block reads its levels from the grouping column's fit-role copy
    # (`_rk_fit_twin!`), and positions each row's group among them. An mm
    # block's levels are its members' joint levels.
    levels_of = grouping.form === :plain ?
        get(level_sources, _rk_level_source_key(grouping), group) : group
    fitted_levels = collection_cell && grouping.form === :plain &&
        haskey(level_sources, _rk_level_source_key(grouping))
    if bucket.completes !== nothing
        priors = _rk_ast_bucket_scale_priors(bucket, bindings, taken)
        active = bucket.completes.active
        _rk_ast_group_completion!(definitions, stmts, taken, draws, levels_of, completed,
            active, K, _rk_bucket_eta(bucket), priors; fitted_levels)
        # The completion's own sampled declarations: its scales, each margin's
        # squared radius and direction, and one standardized draw per level and
        # margin (`z`, sized by the block's levels like the other bucket's).
        # Only the replay of a fit that omitted the response holds them as
        # coordinates; on the fit they are generated.
        _rk_coordinate_record!(coordinates, (; kind=:ranef_completion,
            group=bucket.group, id=bucket.id, bucket_kind=bucket.kind,
            margins=Tuple((m.predictor, m.coefficient) for m in bucket.margins),
            block=completed, active,
            scale=Symbol(draws, ".tau"),
            scales=all(isequal(first(priors)), priors) ? nothing :
                Tuple(Symbol(draws, ".tau_", k) for k in 1:K),
            radii=Tuple(Symbol(draws, ".radius_", k) for k in 1:K),
            directions=Tuple(Symbol(draws, ".direction_", k) for k in 1:K),
            z=Symbol(draws, ".innovation"), scale_priors=Tuple(priors)))
    elseif grouping.form === :gr
        priors = _rk_ast_bucket_scale_priors(bucket, bindings, taken)
        # Law era 9 states the block as its law, except in a collection cell,
        # whose stratified blocks keep their non-centred body.
        _rk_ast_stratified_group_component!(definitions, stmts, taken, draws,
            group, grouping.by, K, _rk_bucket_eta(bucket), priors;
            laws=collection_cell ? nothing : laws)
        # One scale row and factor per stratum of `by`: `tau[levels(by), 1:K]`,
        # or one `tau_k[levels(by)]` per margin when the margins' laws differ
        # (`_rk_ast_stratum_scales`), and `L[levels(by)]`, one `K × K ×
        # levels(by)` value (coordinates `L.<m>.<s>`). The NLME view reads one
        # covariance family per stratum; the coordinate transport pairs each
        # stratum's scales and factor by its `by` label.
        _rk_coordinate_record!(coordinates, (; kind=:stratified_ranef,
            group, by=grouping.by, id=bucket.id, bucket_kind=bucket.kind,
            margins=Tuple((m.predictor, m.coefficient) for m in bucket.margins),
            margin_keys=Tuple(_brm_ranef_margin_key(m) for m in bucket.margins),
            scale=Symbol(draws, ".tau"),
            scales=all(isequal(first(priors)), priors) ? nothing :
                Tuple(Symbol(draws, ".tau_", k) for k in 1:K),
            z=Symbol(draws, ".z"), L=K == 1 ? nothing : Symbol(draws, ".L"),
            scale_priors=Tuple(priors)))
    elseif bucket.decomposition !== nothing || haskey(r2d2s, first(bucket.margins).predictor)
        # Both allocations supply scales to the same group component. The
        # component still owns its correlation factor and standardized draws.
        tau = _rk_ast_fresh_name(string(draws, "_tau"), taken)
        residual = bucket.decomposition === nothing
        r2d2 = residual ? _rk_ast_residual_scales!(stmts, bucket, tau, r2d2s) :
            _rk_ast_ranef_r2d2!(definitions, stmts, bucket, tau, bindings, taken,
                predictors, population_priors, fitted, fit_sources; stem_base=draws)
        _rk_ast_group_component!(definitions, stmts, taken, draws, levels_of, K,
            _rk_bucket_eta(bucket), (); scale_value=tau, fitted_levels,
            laws)
        # Both supply centring scales. Whole-predictor budgets also pair
        # their draws and factor by fitted level and semantic margin.
        _rk_coordinate_record!(coordinates, merge((; kind=:r2d2_ranef,
            group=grouping.form === :plain ? bucket.group : Tuple(grouping.columns),
            form=grouping.form, columns=Tuple(grouping.columns), id=bucket.id,
            residual, margin_keys=Tuple(_brm_ranef_margin_key(m) for m in bucket.margins),
            margins=Tuple((m.predictor, m.coefficient) for m in bucket.margins),
            z=Symbol(draws, ".z"), L=K == 1 ? nothing : Symbol(draws, ".L"), r2d2),
            _rk_joins_columns(grouping) ? (; joint_columns=grouping.columns) : (;)))
    else
        priors = _rk_ast_bucket_scale_priors(bucket, bindings, taken)
        # Known values (`sd(...) = value`, `cor(:, ID) = R`) are inputs: a known
        # scale is its generated input in `tau`, a known correlation a Cholesky
        # factor input in place of the LKJ draw.
        known = any(_brm_is_known_scale, bucket.sd_priors)
        L_value = bucket.known_input
        # A cell keeps the base distribution inside its bounded scalar
        # declaration. The shared tau vector collects its authored margins.
        per_margin = collection_cell && any(prior ->
            Meta.isexpr(prior, :call) && prior.args[1] in (:restricted, :truncated), priors)
        _rk_ast_group_component!(definitions, stmts, taken, draws, levels_of, K,
            _rk_bucket_eta(bucket),
            known ? Any[_rk_known_scale_read(p, law)
                for (p, law) in zip(bucket.sd_priors, priors)] : priors;
            nu=_rk_ast_student_t_nu(bucket.dist, bindings, taken), L_value, dimension,
            fitted_levels, per_margin, laws)
        # Plain groups retain semantic transport metadata at their actual
        # component-owned declarations; other grouping forms remain unpaired.
        # A Student-t block also records its per-level mixing weights; Gaussian
        # records keep their established fields. A known-value block names only
        # its sampled scales (`nothing` at a known margin) and records which
        # values are known. `scale_priors` are the laws emitted for the
        # margins' scales, in margin order (a known scale's is its number).
        # A multi-membership block's record (`:mm_ranef`) is read by adaptive
        # centring alone (`_RK_ADAPTIVE_RECORD_KINDS`); its rows are the joint
        # levels of its member columns.
        grouping.form in (:plain, :mm) &&
            _rk_coordinate_record!(coordinates, merge((;
                kind=grouping.form === :plain ? :ranef : :mm_ranef,
                group=grouping.form === :plain ? bucket.group : Tuple(grouping.columns),
                id=bucket.id, bucket_kind=bucket.kind,
                margins=Tuple((m.predictor, m.coefficient) for m in bucket.margins),
                margin_keys=Tuple(_brm_ranef_margin_key(m) for m in bucket.margins),
                scale=Symbol(draws, ".tau"),
                scales=known ?
                    Tuple(p isa Real ? nothing : Symbol(draws, ".tau_", k)
                          for (k, p) in enumerate(priors)) :
                    !per_margin && all(isequal(first(priors)), priors) ? nothing :
                    Tuple(Symbol(draws, ".tau_", k) for k in 1:K),
                z=Symbol(draws, ".z"),
                L=K == 1 || L_value !== nothing ? nothing : Symbol(draws, ".L"),
                scale_priors=Tuple(priors)),
                bucket.dist === nothing ? (;) : (; mixing=Symbol(draws, ".w")),
                collection_cell && bucket.dist !== nothing ?
                    (; mixing_shape=Symbol(draws, ".mixing_shape")) : (;),
                # A level correlation's factor: its `LKJCholesky`
                # declaration, or the known factor (`level_factor`).
                bucket.level_cor === nothing ? (;) :
                    (; level_correlation=bucket.level_cor.name,
                       level_factor=bucket.level_cor.factor),
                _rk_joins_columns(grouping) ? (; joint_columns=grouping.columns) : (;),
                known || L_value !== nothing ?
                    (; known_scales=Tuple(p isa Real ? p : nothing for p in priors),
                       known_cor=bucket.known_cor) : (;)))
    end
    # One level position per row of a grouping, named for that grouping and
    # read by every bucket over it. A multi-membership column's positions are
    # into its bucket's joint levels, so they are named for those as well, and
    # a `missing` label there marks an absent member (decision 0wliplh).
    indices = Dict{Symbol,Symbol}()
    if grouping.form !== :gr
        for col in grouping.columns
            indices[col] = get!(level_indices, (col, levels_of)) do
                idx = _rk_ast_fresh_name(grouping.form === :mm ?
                    string(group, "_", col, "_level") : string(col, "_level"), taken)
                push!(stmts, Expr(:(=), idx, Expr(:call, grouping.form === :mm ?
                    :brm_member_level_indices : :brm_level_indices, col, levels_of)))
                idx
            end
        end
    end
    # Each `mm(...)` member's weight per row, 0 where the member is absent: its
    # supplied weight, or with omitted weights its presence. A normalized block
    # divides by the rows' totals of these, which must be positive.
    member_weights = Symbol[]
    member_total = nothing
    if grouping.form === :mm
        for (j, col) in enumerate(grouping.columns)
            weight = _rk_ast_fresh_name(string(group, "_", col, "_weight"), taken)
            push!(stmts, Expr(:(=), weight, grouping.weights === nothing ?
                Expr(:call, :brm_member_presence, col) :
                Expr(:call, :brm_member_weights, col, grouping.weights[j])))
            push!(member_weights, weight)
        end
        if grouping.normalize
            member_total = _rk_ast_fresh_name(string(group, "_total"), taken)
            push!(stmts, Expr(:(=), member_total, Expr(:call, :brm_member_total,
                Expr(:call, :.+, member_weights...))))
        end
    end
    # `gr(g; cor=...)`: the levels of every margin are correlated by the
    # factor's `L`, so the rows gather `L * draws` (src/level_correlation.jl).
    gathered = draws
    if bucket.level_cor !== nothing
        grouping.form === :plain || error(
            "RK backend: a level correlation over a `$(grouping.form)` grouping " *
            "is not implemented")
        gathered = _rk_ast_fresh_name(string(draws, "_level"), taken)
        push!(stmts, Expr(:(=), gathered, Expr(:call, :*,
            _rk_ast_level_factor!(stmts, taken, bucket.level_cor), draws)))
    end
    # An ordinary RKPPL gather, so a per-cell query reads only its own row.
    gather_margin(col, margin) = Expr(:ref, gathered, indices[col], margin)
    for (target, margins) in bucket.slices
        if haskey(member_inputs, target)
            source = member_inputs[target]
            group_index = indices[_rk_target_group(grouping, target)]
            effect = effects[(target, bucket.group, bucket.id)]
            # Matrix rows are levels and columns are margins. Pair their
            # indices per observation, including repeated levels and margins.
            column = offsets[target] == 0 ? source : Expr(:call, :.+, source, offsets[target])
            if _rk_legacy_collection_replay()
                nlevels = Expr(:call, :length, Expr(:call, :brm_fit_levels, levels_of))
                selection = Expr(:call, :.+, group_index,
                    Expr(:call, :.*, nlevels, Expr(:call, :.-, column, 1)))
                push!(stmts, Expr(:(=), effect, Expr(:ref, gathered, selection)))
                continue
            end
            # Pair row and margin directly. A supplied effects matrix can
            # have more rows than the fit's level table and coordinates.
            helper = _rk_ast_fresh_name(string(effect, "_gather"), taken)
            definition = :($helper(effects, rows, margins) = begin
                selected = effects[rows .+ size(effects, 1) .* (margins .- 1)]
                return selected
            end)
            push!(definitions, Expr(:macrocall,
                Expr(:., :ReactiveKernels, QuoteNode(Symbol("@kernel"))),
                LineNumberNode(0), definition))
            push!(stmts, Expr(:(=), effect, Expr(:call, helper, gathered, group_index, column)))
            continue
        end
        summands = Any[]
        for margin in margins
            coef = if grouping.form === :gr
                Expr(:ref, draws, :(:), margin)
            elseif grouping.form === :mm
                members = Any[Expr(:call, :.*, member_weights[j], gather_margin(col, margin))
                              for (j, col) in enumerate(grouping.columns)]
                result = Expr(:call, :.+, members...)
                # `normalize` divides a row by its total, so with omitted
                # weights its present members share it equally. Without it,
                # omitted weights are equal `1/M` weights, as SBBRMI's data
                # (`_brm_prepare_mm`) and brms have them.
                if grouping.normalize
                    result = Expr(:call, :./, result, member_total)
                elseif grouping.weights === nothing
                    result = Expr(:call, :./, result, length(members))
                end
                result
            else
                gather_margin(_rk_target_group(grouping, target),
                    positions[margin])
            end
            recipe = bucket.margins[margin].z
            if recipe.kind !== :ones
                value = if recipe.kind === :dummy
                    callee = :brm_dummy
                    Expr(:call, callee, recipe.column, recipe.level)
                else
                    recipe.column
                end
                coef = Expr(:call, :.*, coef, value)
            end
            push!(summands, coef)
        end
        value = length(summands) == 1 ? only(summands) : Expr(:call, :.+, summands...)
        push!(stmts, Expr(:(=), effects[(target, bucket.group, bucket.id)], value))
    end
    stmts
end

# A level correlation's factor as a pure call argument: the sampled
# declaration's name, or the generated input holding the known factor.
_rk_ast_level_factor_value(lc::_BRMLevelCorrelation) =
    lc.kind === :parameter ? lc.name : _rk_level_factor_name(lc)
# A plate cell's field is planned inside its kernel, where no plan-level input
# reaches it, so a known factor stays a `hcat` constant there.
_rk_ast_level_factor_constant(lc::_BRMLevelCorrelation) = Expr(:call, :hcat,
    (Expr(:vect, lc.factor[:, j]...) for j in axes(lc.factor, 2))...)

# The RK value of a level correlation's lower Cholesky factor: the sampled
# `LKJCholesky` declaration by name, or a known correlation's factor as a
# generated input, like a known `cor(:, ID) = R` (`_rk_generated_inputs`).
_rk_ast_level_factor!(stmts, taken, lc::_BRMLevelCorrelation) =
    _rk_ast_level_factor!(stmts, taken, lc, Val(lc.kind))
_rk_ast_level_factor!(_stmts, _taken, lc, ::Val{:parameter}) = lc.name
# RKPPL reads a bound matrix on its row axis. A definition over it is the block's
# level factor, off that axis, as a literal factor's `hcat` definition was.
function _rk_ast_level_factor!(stmts, taken, lc, ::Val{:data})
    name = _rk_ast_fresh_name(string(_rk_level_factor_name(lc), "_value"), taken)
    push!(stmts, Expr(:(=), name, Expr(:call, :copy, _rk_level_factor_name(lc))))
    name
end

# A penalized smooth, as StanBlocks' `_sb_s_generic`/`_sb_t2_generic`: the
# fitted bases stay caller-level values; one block allocates the unpenalized
# coefficients, smoothing scales and standardized penalized coefficients.
function _rk_ast_value_spline(definitions, term, taken)
    X = _rk_ast_fresh_name(string(term.options.id, "_X"), taken)
    nblocks = term.options.kind === :t2 ? 3 : 1
    Z = [_rk_ast_fresh_name(string(term.options.id, "_Z", j), taken) for j in 1:nblocks]
    k = term.options.k
    kval = k isa Tuple ? Expr(:tuple, k...) : k
    fit_columns = get(term.options, :fit_columns, ())
    stmts = Expr[]
    fitted = !isempty(fit_columns)
    if fitted
        # A basis is fitted once to its fit-role axes, a fitted value of the
        # program (`brm_fitted_state`), and evaluated at the rows from it. A
        # `t2` reads its sizes from their fit-role input, through a definition
        # of its own where other values sit beside them.
        fit = _rk_ast_fresh_name(string(term.options.id, "_fit"), taken)
        fitter = term.options.kind === :t2 ? :brm_t2_fit : :brm_tps_fit
        k_fit = get(term.options, :k_fit, nothing)
        if k_fit !== nothing
            sizes(name) = Expr(:tuple, Expr(:ref, name, 1), Expr(:ref, name, 2))
            kval = sizes(k_fit)
            push!(stmts, Expr(:(=), fit, Expr(:call, fitter, fit_columns..., kval)))
            local_k = _rk_ast_fresh_name(string(term.options.id, "_k"), taken)
            push!(stmts, Expr(:(=), local_k, Expr(:call, :copy, k_fit)))
            kval = sizes(local_k)
        else
            push!(stmts, Expr(:(=), fit, Expr(:call, fitter, fit_columns..., kval)))
        end
        fit_columns = (fit,)
    end
    basis = term.options.kind === :t2 ? :brm_t2_basis :
        fitted ? :brm_tps_apply : :brm_tps_basis
    push!(stmts, Expr(:(=), Expr(:tuple, X, Z...),
        Expr(:call, basis, term.columns..., fit_columns..., kval)))
    block = _rk_block_body()
    fixed_basis = _rk_block_argument!(block, :X, X)
    penalized = [_rk_block_argument!(block, "Z$j", Zj) for (j, Zj) in enumerate(Z)]
    fixed = _rk_block_local!(block, :fixed)
    push!(block.statements, Expr(:call, :.~,
        Expr(:ref, fixed, Expr(:call, :axes, fixed_basis, 2)), _rk_ast_dotted(:Flat)))
    parts = Any[Expr(:call, :*, fixed_basis, fixed)]
    scales, draws = Symbol[], [fixed]
    for (j, basis) in enumerate(penalized)
        sd, raw = _rk_block_local!(block, "sd$j"), _rk_block_local!(block, "raw$j")
        push!(scales, sd)
        push!(draws, raw)
        push!(block.statements, Expr(:call, :~, sd,
            Expr(:call, :restricted, Expr(:call, :Normal, 0, 1), 0.0, Inf)))
        push!(block.statements, Expr(:call, :.~,
            Expr(:ref, raw, Expr(:call, :axes, basis, 2)), _rk_ast_dotted(:Normal, 0, 1)))
        push!(parts, Expr(:call, :*, basis, Expr(:call, :.*, sd, raw)))
    end
    doc = @_rk_definition_doc """
        A penalized $(term.options.kind === :t2 ? "tensor-product (`t2`)" : "thin-plate") smooth.

        The unpenalized part `$fixed_basis * $fixed` (flat prior) plus $(nblocks == 1 ?
            "the penalized part `$(only(penalized)) * ($(only(scales)) .* raw1)`" :
            "$nblocks penalized parts `Zj * (sdj .* rawj)`"), each with a half-normal
        scale and standardized coefficients `~ Normal(0, 1)`. Returns the smooth at the rows."""
    push!(stmts, Expr(:call, :~, term.options.id, _rk_ast_block_call!(definitions, taken,
        term.options.kind === :t2 ? "brm_t2_smooth" : "brm_smooth", block,
        Expr(:call, :.+, parts...); doc)))
    stmts, term.options.kind === :t2 ?
        (; sd_rr=scales[1], sd_rn=scales[2], sd_nr=scales[3]) : (; sd=only(scales)),
        Tuple(draws)
end

# `length_scale_floor` in a length-scale prior reads the term's validity floor,
# the main-block value `floors`, or axis `j`'s entry of it (decision 1fk9b29).
function _rk_ast_hsgp_rho_prior(options, floors, j, bindings, taken)
    known = options.rho_prior
    # A known anisotropic length scale holds one value per axis.
    known isa _BRMKnownTermValue && return j === nothing ? known.value : known.value[j]
    prior = _rk_ast_positive_prior(options.rho_prior, bindings, taken)
    get(options, :rho_floor_named, false) || return prior
    _rk_ast_replace_floor_marker(prior, j === nothing ? floors : Expr(:ref, floors, j))
end

_rk_ast_replace_floor_marker(::_BRMLengthScaleFloor, floor) = floor
_rk_ast_replace_floor_marker(value::Expr, floor) =
    Expr(value.head, (_rk_ast_replace_floor_marker(a, floor) for a in value.args)...)
_rk_ast_replace_floor_marker(value, _floor) = value

# An ungrouped HSGP samples one length scale, `rho_iso`, when it is isotropic,
# periodic or has a single axis, and otherwise one scalar `rho_j` per axis
# (`_rk_ast_hsgp_component!`). Its `rho` vector only assembles those scalars,
# so a start or transport addresses these carriers, never `rho`.
_rk_hsgp_length_axes(term) = get(term.options, :cov, :exp_quad) === :space_periodic ?
    (term.options.iso ? 2 : length(term.columns)) :
    (get(term.options, :cov, :exp_quad) === :periodic || term.options.iso ?
        1 : length(term.columns))

function _rk_hsgp_length_carriers(term)
    axes = _rk_hsgp_length_axes(term)
    axes == 1 ? :rho_iso : Tuple(Symbol(:rho_, j) for j in 1:axes)
end

# The term's statements, the sampled block locals of a grouped or
# hyper-predicted term (`_rk_ast_hsgp_grouped`; `nothing` for an ungrouped one),
# and the name of its fitted interval (`_rk_ast_hsgp_fit!`; `nothing` when it
# has none). This is the spelling through 0.2.440, which `_rk_ast_value_hsgp`
# (src/rk_smooth_program.jl) packages into two statements; it is emitted as it
# is for replay (`_rk_legacy_smooth`) and for a record member's term. A spatial
# × periodic term is written by `_rk_ast_value_space_periodic_hsgp`
# (src/rk_space_periodic.jl), which `_rk_ast_value_hsgp` hands it to first.
function _rk_ast_term_hsgp(definitions, term, taken, bindings; collection_cell=false)
    stmts = Expr[]
    term = _rk_ast_hsgp_settings!(stmts, term, taken)
    options = term.options
    periodic = get(options, :cov, :exp_quad) === :periodic
    grouped = haskey(options, :group_index) || !isempty(get(options, :hyper_plans, ()))
    # The length-scale floor exists only where a prior or hyper-predictor reads it.
    floor_read = options.rho_truncated || get(options, :rho_floor_named, false) ||
        any(p -> p.hyper === :length_scale, get(options, :hyper_plans, ()))
    floors = nothing
    fit = nothing
    if periodic
        # The periodic basis is prepared data; its effect reads the matrix and
        # harmonic frequencies, computed by an explicit RK graph.
        PHI = _rk_ast_fresh_name(string(options.id, "_PHI"), taken)
        omega2 = _rk_ast_fresh_name(string(options.id, "_omega2"), taken)
        basis = _rk_ast_hsgp_periodic_basis_graph!(definitions, term, taken)
        basis_call = Expr(:call,
            basis, only(term.columns), _rk_hsgp_mask_actuals(term)...,
            options.modes, options.settings)
        if collection_cell
            # Per-cell submodels bind one local per statement. Both arrays
            # come from the same data-only Fourier basis computation.
            pair = _rk_ast_fresh_name(string(options.id, "_basis"), taken)
            push!(stmts, :($pair = $basis_call), :($PHI = $pair[1]), :($omega2 = $pair[2]))
        else
            push!(stmts, Expr(:(=), Expr(:tuple, PHI, omega2), basis_call))
        end
        floor_read && (floors = _rk_ast_hsgp_periodic_floor!(
            definitions, stmts, term, taken, bindings))
        inputs = Pair{Symbol,Any}[:PHI => PHI, :omega2 => omega2]
        extent = collection_cell ? :(1:length(omega2)) : :(axes(PHI, 2))
    else
        # A squared-exponential effect reads its axes; its spectral graph
        # composes the basis graph, so the main block names no basis values.
        fit = _rk_hsgp_fitted(term) ? _rk_ast_hsgp_fit!(definitions, stmts, term, taken) :
            nothing
        floor_read && (floors = _rk_ast_hsgp_floor!(definitions, stmts, term, taken; fit))
        inputs = Pair{Symbol,Any}[a => c for (a, c) in
            zip(_rk_hsgp_axis_inputs(term), term.columns)]
        # A `rows=` mask follows the axes into the basis graph, then the
        # fitted interval.
        append!(inputs, (formal => actual for (formal, actual) in
            zip(_rk_hsgp_mask_formals(term), _rk_hsgp_mask_actuals(term))))
        fit === nothing || push!(inputs, :fit => fit)
        # Then the size and settings the basis graph reads; the weights' extent
        # is the basis size `prod(modes)`, an input's value.
        settings = _rk_hsgp_basis_setting_formals(term)
        append!(inputs, (formal => actual for (formal, actual) in
            zip(settings, _rk_hsgp_setting_actuals(options, settings))))
        extent = :(1:prod(modes))
    end
    if grouped
        call, locals = _rk_ast_hsgp_grouped(definitions, stmts, term, inputs, floors, extent,
            taken, bindings)
        push!(stmts, Expr(:call, :~, options.id, call))
        return stmts, locals, fit
    end
    axes = _rk_hsgp_length_axes(term)
    rho_priors = [_rk_ast_hsgp_rho_prior(options, floors, axes == 1 ? nothing : j,
        bindings, taken) for j in 1:axes]
    sigma_prior = _rk_ast_positive_prior(options.sigma_prior, bindings, taken)
    rho = axes == 1 ? :rho_iso : :rho
    # The weights' spectral scales are a value of the component (`spectral_scale`).
    at = get(options, :at, nothing)
    multiply = get(options, :multiply, nothing)
    scales, value = _rk_ast_hsgp_value_graph!(definitions, term, taken,
        [a => a for a in first.(inputs)], :sigma, rho, :beta_raw, :spectral_scale,
        bindings; at, multiply)
    component_inputs = copy(inputs)
    at === nothing || push!(component_inputs, :row_index => at)
    multiply === nothing || push!(component_inputs, :multiplier => multiply)
    _rk_ast_hsgp_component!(definitions, stmts, taken, options.id, component_inputs, floors,
        rho_priors, sigma_prior, value, extent; scales, truncated=options.rho_truncated,
        base=periodic ? "brm_periodic_hsgp_effect" : "brm_hsgp_effect")
    stmts, nothing, fit
end

# The term's size and settings as fitted values of the program, from its
# fit-role inputs alone (`<id>_modes = copy(<id>_modes_fit)`), so a fitted state
# exports them like any other fit and every graph reads them by these names.
function _rk_ast_hsgp_settings!(stmts, term, taken)
    options = term.options
    modes = _rk_ast_fresh_name(string(options.id, "_modes"), taken)
    settings = _rk_ast_fresh_name(string(options.id, "_settings"), taken)
    push!(stmts, Expr(:(=), modes, Expr(:call, :copy, options.modes)),
        Expr(:(=), settings, Expr(:call, :copy, options.settings)))
    _RKTermSpec(term.kind, term.columns, merge(options, (; modes, settings)),
        term.addressee, term.label)
end

_rk_plan_summary(plan::_RKValuePlan) = string(
    _rk_num_coefficients(plan.regression), " population coefficients and ",
    length(plan.observations), " value-based responses")

# Observation records carry their whole formula tree in their types; this scan
# reads them as syntax.
Base.@nospecializeinfer function _rk_needs_value_plan(@nospecialize(program), @nospecialize(observations))
    # An `mi()` response states its completion, which only the value plan emits.
    any(observation -> _brm_missing_response_plan(observation.lhs; prefix="RK backend") !== nothing,
        observations) && return true
    assignments = Set(op.name for op in program.operations if op.role === :assignment)
    predictors = Set(op.name for op in program.operations if op.role === :predictor)
    value_parents = union(assignments, predictors)
    any(op -> op.role === :predictor && any(in(value_parents), op.dependencies),
        program.operations) && return true
    row_assignments = Set{Symbol}()
    for op in program.operations
        op.role === :assignment || continue
        any(in(predictors), op.dependencies) && return true
        expression = _brm_prepare_expr(last(getargs(op.expression)))
        _rk_has_value_call(expression) && return true
        _rk_assignment_reads_rows(expression, program.context.data) && push!(row_assignments, op.name)
    end
    for observation in observations
        rhs = observation.rhs
        rhs isa ExprColumn || continue
        args = getargs(rhs)
        isempty(args) && continue
        # A scalar family can consume constants or sampled values without a
        # regression formula. It uses the same ordinary value observation as
        # an authored array reader; no population intercept is synthesized.
        family = _brm_unwrapped_response_law(rhs)
        head = family isa ExprColumn ? getf(family) : nothing
        # `family_by`: one value observation through its density (rk_family_by.jl).
        head === family_by && return true
        head === MixtureModel && _rk_mixture_value_weights(program, family) &&
            return true
        # A censored delay observes through its BRM-owned law
        # (`brm_censored_delay`, `censored_delays.jl`).
        _brm_is_censored_delay(head) && return true
        # Heterogeneous and custom mixtures retain each component's ordinary
        # value and source-graph boundary. The legacy formula planner has a
        # fixed location/scale record and cannot carry these signatures, nor the
        # components `_rk_mixture_value_component` names.
        if head === MixtureModel
            components = first(getargs(family))
            if components isa Union{AbstractVector,Tuple} && !isempty(components) &&
                all(component -> component isa ExprColumn, components) &&
                    (!allequal(map(getf, components)) ||
                     any(component -> getf(component) isa Function, components) ||
                     any(component -> _rk_mixture_value_component(component,
                         family !== rhs), components))
                return true
            end
        end
        # An `Ordinal` with explicit thresholds reads a vector the model gives;
        # the formula route only allocates its implicit thresholds.
        head === Ordinal && length(getargs(family)) in (4, 5) && return true
        # A categorical response owns fitted level coding and a whole simplex;
        # it is not a scalar response merely because it has no formula location.
        head === Categorical && continue
        # A class block's marker reads its predictor's rows; the formula route
        # emits that predictor's coefficient block (`_brm_class_logits`).
        _brm_class_block_ref(family) === nothing || continue
        # The joint family consumes one mean per outcome and a whole factor.
        # Its constructor is a function, but it must use joint row lowering,
        # rather than scalar broadcasting through the caller-owned value route.
        head === MvNormalCholesky && continue
        # Caller-owned scalar RHS constructors use the ordinary value/source
        # protocol. Their sampled parents need no synthetic formula predictor.
        if head !== nothing && head !== LocationScale &&
                !(head isa Type && head <: Distribution) &&
                !(head in _RK_ASSIGNMENT_CALLABLES)
            return true
        end
        # The formula route has one `Beta` law. Any other spelling of its shapes,
        # links or wrappers is an ordinary value law, not a refusal.
        head === Beta && !_rk_beta_formula_law(program, rhs, collect(predictors)) &&
            return true
        if head === LocationScale || (head isa Type && head <: UnivariateDistribution)
            reachable = _brm_reachable_operations(program,
                _brm_prepared_references(_brm_prepare_expr(family)))
            isempty(intersect(predictors, reachable)) && return true
            # A law reading a named rowwise expression needs the same value
            # emitter as its inline spelling, including through assignment chains.
            isdisjoint(row_assignments, reachable) || return true
            # A location or scale computed inline from model values
            # (`NegativeBinomial2(exp(dev) * s, phi)`) is the value it would be
            # assigned first (`mu = exp(dev) * s`), which this route lowers.
            any(arg -> _rk_computed_argument(program, head, arg, collect(predictors)),
                getargs(family)) && return true
            # A law argument read from data is a runtime input of the program.
            any(((index, arg),) -> _rk_data_law_argument(program, head, index, arg, predictors),
                enumerate(getargs(family))) && return true
        end
        # A formula response may put a shape before its location (Weibull,
        # Student-t, binomial trials). An assignment in that slot does not
        # make the formula location an arbitrary whole-array reader.
        any(arg -> arg isa NamedColumn && name(arg) in predictors, args) && continue
        first(args) isa NamedColumn && name(first(args)) in assignments && return true
    end
    false
end

# Families a mixture's components may share that the formula route has no
# component record for (`_rk_classify_mixture_component`).
const _RK_MIXTURE_VALUE_FAMILIES = (LogNormal, Exponential, Weibull, Cauchy, TDist)

# Whether a component of a one-family mixture needs the value route: its family
# has no record on the formula route, or it is a Gamma or Beta outside the mean
# spelling. That route's evidence and weights have no Gamma or Beta mixture, so
# under a response wrapper every spelling of the two takes this one.
function _rk_mixture_value_component(component, wrapped::Bool)
    head = getf(component)
    head in _RK_MIXTURE_VALUE_FAMILIES && return true
    wrapped && head in (Gamma, Beta) && length(getargs(component)) == 2 && return true
    !_rk_mixture_mean_spelling(component)
end

# The formula route reads a Gamma or Beta mixture component only in its mean
# spelling, `Gamma(alpha, mu/alpha)` or `Beta(mu*kappa, (1-mu)*kappa)` (either
# factor order), as `_rk_classify_mixture_component` does. Any other spelling,
# such as `Gamma(shape, scale)` or `Beta(a, b)`, is an ordinary value law of the
# native mixture. Other families, and arities the classifier reports, stay put.
function _rk_mixture_mean_spelling(component)
    head, cargs = getf(component), getargs(component)
    head in (Gamma, Beta) && length(cargs) == 2 || return true
    if head === Gamma
        scale = cargs[2]
        return scale isa ExprColumn && getf(scale) === (/) && isempty(getkwargs(scale)) &&
            length(getargs(scale)) == 2 && _rk_gamma_same_alpha(cargs[1], getargs(scale)[2])
    end
    shapes = map(_rk_mixture_beta_factors, cargs)
    any(isnothing, shapes) && return false
    orders((a, b)) = ((a, b), (b, a))
    any(orders(shapes[1])) do (mu, kappa)
        any(orders(shapes[2])) do (complement, other)
            complement isa ExprColumn && getf(complement) === (-) &&
                length(getargs(complement)) == 2 && isequal(first(getargs(complement)), 1) &&
                _rk_gamma_same_alpha(mu, last(getargs(complement))) &&
                _rk_gamma_same_alpha(kappa, other)
        end
    end
end

# Shared literals, simplexes and sampled complements retain their structural
# route. Computed/row weights use the ordinary value graph, whose reachability
# includes predictors read only by the weights and their group-scale priors.
function _rk_mixture_value_weights(program, family)
    args = getargs(family)
    length(args) == 2 || return false
    weights = args[2]
    parameters = Set(op.name for op in program.operations if op.role === :parameter)
    weights isa NamedColumn && name(weights) in parameters && return false
    if weights isa Union{AbstractVector,Tuple}
        all(w -> w isa Real, weights) && return false
        length(weights) == 2 &&
            _rk_mixture_complement(weights[1], weights[2], parameters) !== nothing &&
            return false
    end
    true
end

_rk_ast_value_distribution(distribution, bindings, taken) =
    _rk_ast_value_distribution(distribution.callable, distribution, bindings, taken)

# BRM authors Julia's LocationScale/TDist composition; RKPPL authors the same
# family in Stan argument order as StudentT(nu, location, scale).
function _rk_ast_value_distribution(::Type{LocationScale}, distribution, bindings, taken)
    isempty(distribution.kwargs) && length(distribution.args) == 3 || error(
        "RK backend: a Student-t response needs LocationScale(mu, scale, TDist(nu))")
    location, scale, base = distribution.args
    base isa _BRMPreparedExpr && base.callable === TDist &&
        isempty(base.kwargs) && length(base.args) == 1 || error(
        "RK backend: a LocationScale response must wrap TDist(nu)")
    _rk_ast_dotted(:StudentT,
        _rk_value_expr!(bindings, only(base.args), taken),
        _rk_value_expr!(bindings, location, taken),
        _rk_value_expr!(bindings, scale, taken))
end

_rk_ast_value_distribution(callable, distribution, bindings, taken) =
    _rk_ast_value_call(callable, distribution, bindings, taken)

function _rk_ast_value_distribution(::Type{MixtureModel}, distribution, bindings, taken)
    _rk_ast_mixture_distribution(distribution, bindings, taken) do _, component
        _rk_ast_value_distribution(component, bindings, taken)
    end
end

# One mixture/weight assembly for ordinary constructors and custom density
# providers, preserving the same scalar, row, tuple and default-weight forms.
function _rk_ast_mixture_distribution(component_expr, distribution, bindings, taken)
    isempty(distribution.kwargs) && length(distribution.args) in (1, 2) || error(
        "RK backend: MixtureModel needs components and optional probabilities")
    components = first(distribution.args)
    entries = components isa Tuple ? components :
        components isa _BRMPreparedExpr && components.callable === Base.vect ?
        components.args : error("RK backend: MixtureModel components must be a vector or tuple")
    isempty(entries) && error("RK backend: MixtureModel components must be nonempty")
    component_calls = map(enumerate(entries)) do (k, component)
        component isa _BRMPreparedExpr || error(
            "RK backend: MixtureModel component $k must be a distribution call")
        isempty(component.kwargs) || error(
            "RK backend: MixtureModel component $k takes no constructor keywords")
        component_expr(k, component)
    end
    component_rows = _rk_ast_dotted(:vcat, component_calls...)
    length(distribution.args) == 1 &&
        return _rk_ast_dotted(:MixtureModel, component_rows)
    weights = distribution.args[2]
    row_weights = _brm_has_row_ref(weights)
    probabilities = if weights isa Tuple
        entries = map(w -> _rk_value_expr!(bindings, w, taken), weights)
        row_weights ? _rk_ast_dotted(:vcat, entries...) : Expr(:vect, entries...)
    else
        _rk_value_expr!(bindings, weights, taken)
    end
    row_weights || (probabilities = Expr(:call, :Ref, probabilities))
    _rk_ast_dotted(:MixtureModel, component_rows, probabilities)
end

function _rk_ast_value_call(callable, distribution, bindings, taken; joint=false)
    callee = _rk_value_callee!(bindings, callable, taken)
    args = map(arg -> _rk_value_expr!(bindings, arg, taken), distribution.args)
    joint ? Expr(:call, callee, args...) : _rk_ast_dotted(callee, args...)
end

# The prepared record's cutpoint vector is one value shared by every
# observation. An unprepared one-argument call keeps the ordinary spelling.
function _rk_ast_value_distribution(::Type{OrderedLogistic}, distribution, bindings, taken)
    length(distribution.args) == 2 ||
        return _rk_ast_value_call(OrderedLogistic, distribution, bindings, taken)
    eta, cutpoints = map(arg -> _rk_value_expr!(bindings, arg, taken), distribution.args)
    _rk_ast_dotted(:OrderedLogistic, eta, Expr(:call, :Ref, cutpoints))
end

# RKPPL's explicit ordinal: tags by name, shared thresholds, positional
# discrimination and one threshold-effect row per observation. The record is
# BRM's prepared one (implicit thresholds), an `Ordinal` the model gave its
# thresholds (`_brm_prepare_explicit_ordinal`), or a cell's
# (`_rk_kernel_observation_distribution`); all carry `discrimination=`.
function _rk_ast_value_distribution!(statements, ::Type{Ordinal}, observation,
        distribution, bindings, taken, vectors; coordinates=nothing, definitions=nothing)
    length(distribution.args) == 4 ||
        return _rk_ast_value_call(Ordinal, distribution, bindings, taken)
    structure, link, eta, thresholds = distribution.args
    keys(distribution.kwargs) == (:discrimination,) || error(
        "RK backend: response `$(observation.name)` ordinal keywords " *
        "$(keys(distribution.kwargs)) are not a prepared ordinal record")
    eta, effects = if eta isa _BRMPreparedExpr && eta.callable === _brm_threshold_eta
        extent = _rk_threshold_extent(vectors, thresholds.name)
        _rk_ast_value_threshold_effects!(statements, observation.name, eta, extent,
            bindings, taken; coordinates)
    else
        eta, ()
    end
    _rk_ast_dotted(:Ordinal, Expr(:call, nameof(typeof(structure))),
        Expr(:call, nameof(typeof(link))), _rk_value_expr!(bindings, eta, taken),
        Expr(:call, :Ref, _rk_value_expr!(bindings, thresholds, taken)),
        _rk_value_expr!(bindings, distribution.kwargs.discrimination, taken), effects...)
end
_rk_ast_value_distribution!(statements, callable, observation, distribution, bindings,
    taken, vectors; coordinates=nothing, definitions=nothing) = _rk_ast_value_distribution(callable, distribution,
    bindings, taken)

# Keep the native RKPPL mixture head. Each component uses the same constructor
# lowering or density-source provider as a plain observation; RK composes the
# resulting graphs and owns their scheduling and shared-work hoisting.
function _rk_ast_value_distribution!(statements, ::Type{<:MixtureModel}, observation,
        distribution, bindings, taken, vectors; coordinates=nothing, definitions)
    _rk_ast_mixture_distribution(distribution, bindings, taken) do k, component
        entry = _rk_emit_density_source!(definitions, bindings, taken,
            Symbol(observation.name, "_component_", k), component)
        entry === nothing && return _rk_ast_value_distribution(component, bindings, taken)
        _rk_ast_dotted(:LogDensity, entry,
            (_rk_value_expr!(bindings, arg, taken) for arg in component.args)...)
    end
end

function _rk_ast_value_threshold_effects!(statements, response, eta, extent,
        bindings, taken; coordinates=nothing)
    location, columns, coefficients, n_cut = eta.args
    names = [_rk_value_expr!(bindings, column, taken) for column in columns]
    beta = _rk_value_expr!(bindings, coefficients, taken)
    # `_BRMThresholdPrior{false}`: independent standard normals, stage-major.
    push!(statements, Expr(:call, :.~, Expr(:ref, beta,
            Expr(:call, :(:), 1, length(names)), Expr(:call, :(:), 1, extent)),
        _rk_ast_dotted(:Normal, 0.0, 1.0)))
    _rk_coordinate_record!(coordinates, (; kind=:threshold_coefficients,
        declaration=beta, response, terms=Tuple(names), stages=n_cut))
    design = _rk_ast_fresh_name(string(response, "_threshold_X"), taken)
    push!(statements, Expr(:(=), design, Expr(:call, :hcat, names...)))
    effects = _rk_ast_fresh_name(string(response, "_threshold_effects"), taken)
    push!(statements, Expr(:(=), effects, Expr(:call, :*, design, beta)))
    (location, (Expr(:call, :eachrow, effects),))
end

# A response argument computed from model values. The formula route reads a
# linear predictor bare, or bare inside its own link and shape spellings:
# `logistic(eta)`, `TDist(nu)`, Gamma's `mu/alpha` and Beta's `mu*kappa` /
# `(1-mu)*kappa`. Any other expression over a predictor, parameter or
# assignment is an ordinary model value.
function _rk_computed_argument(program, head, arg, predictors::Vector{Symbol})
    arg isa ExprColumn || return false
    _rk_strip_logistic(arg, predictors) === nothing || return false
    _rk_formula_shape_argument(head, arg, predictors) && return false
    reachable = _brm_reachable_operations(program,
        _brm_prepared_references(_brm_prepare_expr(arg)))
    any(op -> op.name in reachable, program.operations)
end
# A response law argument read from data — a scalar data field, a
# `name = constant(expr)` value, a per-row column or a plain alias of one
# (`sd_obs = s`), also inside a formula shape spelling such as Gamma's
# `mu/alpha` — is a runtime input of the program: this route binds it by name
# from the design (user principle `0ikeidi`: numeric values are never baked
# into model source). The formula route reads data in a law only as binomial
# trials; it refuses a data scale or shape, and would otherwise have to fold the
# value into a literal. A predictor shadows a same-named data column, as in the
# formula route's slots. The cutpoints and category predictors of a leveled
# response are not scalar law arguments, and keep the formula route's refusal.
function _rk_data_law_argument(program, head, index::Integer, arg, predictors)
    index == 1 && head in (Binomial, BetaBinomial, BetaBinomial2) && return false
    head in (OrderedLogistic, Ordinal, CategoricalLogit) && return false
    _rk_reads_data(program, arg, predictors)
end
_rk_reads_data(_program, _arg, _predictors) = false
function _rk_reads_data(program, arg::NamedColumn, predictors)
    name(arg) in predictors && return false
    parent(arg) isa DataColumn || _rk_is_data_alias(program, name(arg))
end
_rk_reads_data(program, arg::ExprColumn, predictors) =
    any(a -> _rk_reads_data(program, a, predictors), getargs(arg))
# An assignment that only renames a data field, directly or through other such
# assignments. A literal or a computed assignment keeps the route it had.
function _rk_is_data_alias(program, key::Symbol)
    index = findfirst(op -> op.name === key, program.operations)
    role = isnothing(index) ? :extension : program.operations[index].role
    role === :extension && return haskey(program.context.data, key)
    role === :assignment || return false
    target = _brm_prepare_expr(last(getargs(program.operations[index].expression)))
    target isa _BRMPreparedRef && _rk_is_data_alias(program, target.name)
end

_rk_formula_shape_argument(_head, _arg, _predictors) = false
_rk_formula_shape_argument(::Type{<:LocationScale}, arg, _predictors) = getf(arg) === TDist
_rk_formula_shape_argument(::Type{<:Gamma}, arg, predictors) =
    getf(arg) === (/) && _rk_is_predictor_ref(first(getargs(arg)), predictors)
function _rk_formula_shape_argument(::Type{<:Beta}, arg, predictors)
    _rk_beta_product(arg) && length(getargs(arg)) == 2 || return false
    # The formula route pairs a named or literal concentration across both
    # shapes. An inline calculation such as exp(a) stays on the value route.
    shape(mu, kappa) = kappa isa Union{Number,NamedColumn} &&
        (_rk_is_predictor_ref(mu, predictors) ||
            any(p -> _rk_beta_is_complement(mu, p), predictors))
    a, b = getargs(arg)
    shape(a, b) || shape(b, a)
end

# Whether a whole response law is the formula route's `Beta`: unwrapped,
# `Beta(mu*kappa, (1-mu)*kappa)` with a `logit(mu)` predictor and one `kappa` in
# both shapes, which is a number, a scalar or a `log(kappa)` predictor. Each
# shape alone cannot tell: `mu*kappa2` is a formula spelling that does not match
# `mu*kappa`.
function _rk_beta_formula_law(program, law, predictors::Vector{Symbol})
    law isa ExprColumn && getf(law) === Beta || return false
    shapes = getargs(law)
    length(shapes) == 2 || return false
    all(s -> _rk_beta_product(s) && length(getargs(s)) == 2, shapes) || return false
    first_factors, second_factors = map(getargs, shapes)
    orders(factors) = (factors, reverse(factors))
    any(orders(first_factors)) do (mu, kappa)
        _rk_is_predictor_ref(mu, predictors) &&
            _rk_authored_link(program, name(mu)) === :logit &&
            (kappa isa Number || kappa isa NamedColumn) &&
            (!_rk_is_predictor_ref(kappa, predictors) ||
                _rk_authored_link(program, name(kappa)) === :log) &&
            any(orders(second_factors)) do (complement, other)
                _rk_beta_is_complement(complement, name(mu)) &&
                    _rk_gamma_same_alpha(kappa, other)
            end
    end
end
# The link a predictor's declaration names, `nothing` if it is not a function.
function _rk_authored_link(program, key::Symbol)
    op = only(op for op in program.operations if op.name === key && op.role === :predictor)
    link = first(_peel_lp_lhs(first(getargs(op.expression))))
    link isa Function ? nameof(link) : nothing
end

# A bare-column reduction is scalar on the structural route. A computed
# operand such as `sum(sigma .* x)` still needs elementwise arithmetic first.
_rk_assignment_reads_rows(_, _data) = false
_rk_assignment_reads_rows(ref::_BRMPreparedRef, data) =
    _brm_has_row_ref(ref) && get(data, ref.name, nothing) isa AbstractVector
function _rk_assignment_reads_rows(expr::_BRMPreparedExpr, data)
    expr.callable in _RK_ASSIGNMENT_REDUCTIONS && length(expr.args) == 1 &&
        only(expr.args) isa _BRMPreparedRef && return false
    any(arg -> _rk_assignment_reads_rows(arg, data), expr.args) ||
        any(arg -> _rk_assignment_reads_rows(arg, data), values(expr.kwargs))
end

_rk_has_value_call(_) = false
function _rk_has_value_call(expression::_BRMPreparedExpr)
    expression.callable in _RK_ASSIGNMENT_CALLABLES || return true
    any(_rk_has_value_call, expression.args) ||
        any(_rk_has_value_call, values(expression.kwargs))
end

# The predictors a population prior may address: the plan's, and those of the
# model it left out because no likelihood reaches them (an omitted response's).
# A prior addressing one samples nothing here, and a name the model does not
# declare still fails.
Base.@nospecializeinfer function _rk_declared_predictors(@nospecialize(brmi::BRMI), predictor_order)
    declared = collect(Symbol, predictor_order)
    planned = Set(declared)
    for (key, raw) in _brm_operation_entries(brmi)
        key in planned && continue
        operation = _named_op(raw)
        operation isa ExprColumn{typeof(~)} && _brm_operation_role(operation) === :predictor &&
            push!(declared, key)
    end
    declared
end

# Model-wide orchestration over already boxed plan carriers. Do not infer this
# loop again from each source BRMI's NamedTuple type; term-level helpers still
# dispatch on the expression values they consume.
Base.@nospecializeinfer function _rk_predictor_components(@nospecialize(brmi::BRMI), context, predictor_order, columns,
        derived, taken, parameters)
    predictors = _RKPredictorSpec[]
    priors = _RKPopulationPrior[]
    r2d2_priors = _RKR2D2Prior[]
    horseshoe_priors = _RKHorseshoePrior[]
    r2d2_vectors = _RKVectorParameter[]
    buckets, lookup = _rk_plan_ranef_buckets(
        brmi, context, predictor_order, columns, taken, derived)
    me_sources = Set{Symbol}()
    matched_defaults = Set{Int}()
    available = _rk_declared_predictors(brmi, predictor_order)
    for target in predictor_order
        spec, term_priors, r2d2, hs = _rk_plan_predictor(
            brmi, context, target, available, columns, derived,
            taken, lookup, me_sources; tolerant_default=true, matched_defaults)
        push!(predictors, spec)
        _rk_fit_joint_r2d2_columns!(derived, columns, taken, context.data, spec.terms,
            lookup, target)
        append!(priors, term_priors)
        append!(horseshoe_priors, hs)
        # Structured latent coefficients use dedicated prior cells rather
        # than design columns, but still own a whole-coefficient default.
        if !isempty(term_priors) || !isempty(hs) || r2d2 !== nothing
            for (index, prior) in enumerate(effect_priors(brmi))
                prior.predictor === _EFFECT_COLON &&
                    prior.coefficient === _EFFECT_COLON &&
                    push!(matched_defaults, index)
            end
        end
        r2d2 === nothing && continue
        push!(r2d2_priors, r2d2.prior)
        append!(parameters, r2d2.scalars)
        push!(r2d2_vectors, r2d2.phi)
    end
    _brm_validate_population_effect_defaults(brmi, matched_defaults)
    isempty(r2d2_priors) || _rk_check_residual_buckets(buckets, r2d2_priors)
    for predictor in predictors, term in predictor.terms
        source = haskey(term.options, :zero_source) ? term.options.zero_source :
            term.kind in (:monotonic, :monotonic_summand) ? term.options.source : nothing
        source === nothing || (columns[source] = context.data[source])
    end
    vectors = [_rk_plan_monotonic_vectors!(predictors); r2d2_vectors]
    (; predictors, priors, r2d2_priors, horseshoe_priors, buckets, vectors)
end

# Leveled families own their response coding and implicit threshold vectors as
# formula semantics (`_brm_prepare_response`, the record SBBRMI's emitted
# `<response>_cutpoints` reads). A response whose location
# is an authored value takes the same record as a formula-predictor location.
const _RK_VALUE_LEVELED_HEADS = (OrderedLogistic, Ordinal, CategoricalLogit)

Base.@nospecializeinfer function _rk_value_leveled_responses(@nospecialize(observations), data)
    records = Dict{Symbol,Any}()
    for observation in observations
        rhs, lhs = observation.rhs, observation.lhs
        # `weighted(law, fweights(n) | weights(w))` scales each row's log density
        # of the law, which is prepared as the unweighted law would be (snag
        # build-an-rkbrmi-b233ad49); `_rk_value_leveled_law` re-wraps it, and
        # `_brm_observation_weight_plan` below checks the wrapper's syntax.
        weighted_rhs = rhs isa ExprColumn && getf(rhs) === weighted &&
            !isempty(getargs(rhs)) ? rhs : nothing
        weighted_rhs === nothing || (rhs = first(getargs(weighted_rhs)))
        # `coarsened(Ordinal(...); upper)` codes its response as its base does.
        # An omitted response draws from that base law (below), so its upper
        # column may be omitted as well.
        omitted = lhs isa NamedColumn &&
            get(data, name(lhs), nothing) isa _BRMAbsentResponse
        range_plan = rhs isa ExprColumn && getf(rhs) === coarsened ?
            _brm_response_modifier_plan(rhs; prefix="RK backend", omitted) : nothing
        range_plan === nothing || (rhs = range_plan.base)
        rhs isa ExprColumn && getf(rhs) in _RK_VALUE_LEVELED_HEADS || continue
        lhs isa NamedColumn && parent(lhs) isa DataColumn || continue
        raw = get(data, name(lhs), nothing)
        raw isa AbstractVector && !(raw isa AbstractVector{<:AbstractVector}) || continue
        prepared = _brm_prepare_response(observation.key, rhs, raw;
            training=_rk_value_response_training(observation.key, rhs, raw))
        explicit = getf(rhs) === Ordinal && prepared.fit === nothing
        upper = range_plan === nothing || raw isa _BRMAbsentResponse ? nothing :
            explicit ?
            _rk_value_coarsened_explicit_upper(observation.key, range_plan, prepared,
                raw, data) :
            _rk_value_coarsened_upper(observation.key, range_plan, prepared, raw, data)
        weight = weighted_rhs === nothing ? nothing : (; rhs=weighted_rhs,
            plan=_brm_observation_weight_plan(weighted_rhs, observation.key, raw;
                prefix="RK backend"))
        records[observation.key] = (; raw, head=getf(rhs), prepared, upper, explicit, weight)
    end
    records
end

# A leveled response's prepared law, inside its `weighted(...)` wrapper when it
# has one: `_rk_value_observation_weight` then observes the prepared law and
# binds the checked weight column, exactly as for any other weighted response.
_rk_value_leveled_law(entry) = entry.weight === nothing ? entry.prepared.distribution :
    ExprColumn(weighted, entry.prepared.distribution, last(getargs(entry.weight.rhs)))

# Coarsened evidence over an explicit-threshold `Ordinal` (snag
# ordinal-explicit-149b4a5f): both ends are category codes, the explicit form's
# response values, so they bind as data, with no level table. RKPPL's
# `interval_censored` event `(lower, upper]` reads the response as the lower
# code minus one and `upper` as the upper code.
function _rk_value_coarsened_explicit_upper(key::Symbol, plan, prepared, raw, data)
    upper_name = name(plan.upper)
    lo, hi = _brm_coarsened_explicit_codes(key, raw,
        _brm_coarsened_upper_labels(plan.upper, data), upper_name; prefix="RK backend")
    coded = Symbol(key, :_upper_level)
    haskey(data, coded) && error(
        "RK backend: `coarsened` response `$key` binds its upper codes as " *
        "`$coded`, which the data already holds; rename that column")
    (; codes=hi, below=lo .- 1, coded, modifier=_BRMResponseModifierPlan(:coarsened,
        prepared.distribution, nothing, NamedColumn(coded, DataColumn(hi))))
end

# A coarsened response's upper labels, checked against the response's fitted
# levels, and the name of their in-graph codes (`brm_prepared_indices`): the
# upper end of RKPPL's `interval_censored` event, whose open lower end is the
# coded response minus one (`brm_prepared_indices_below`).
function _rk_value_coarsened_upper(key::Symbol, plan, prepared, raw, data)
    labels = _brm_coarsened_upper_labels(plan.upper, data)
    _, codes = _brm_coarsened_codes(key, prepared.fit.levels, raw, labels;
        prefix="RK backend")
    coded = Symbol(key, :_upper_level)
    haskey(data, coded) && error(
        "RK backend: `coarsened` response `$key` codes its upper column as " *
        "`$coded`, which the data already holds; rename that column")
    (; labels, coded, modifier=_BRMResponseModifierPlan(:coarsened,
        prepared.distribution, nothing, NamedColumn(coded, DataColumn(codes))))
end

# A leveled response's levels on a frozen replay are the fit's: an
# `OrderedLogistic` level count, so a design's outcomes, or an omitted response,
# bind to the fitted program; an `Ordinal` or `CategoricalLogit` level table, so
# the rows are coded against the training levels as the emitted level table
# (`_rk_response_level_table!`) codes them. Otherwise the response's own.
function _rk_value_response_training(key::Symbol, rhs, raw)
    _brm_frozen_replay() === nothing && return nothing
    _brm_fitted(values -> _brm_prepare_response(key, rhs, values).fit,
        :response_levels, key, raw)
end

# Fitted level coding runs in emitted source from the original labels, as on
# the formula-predictor route. `OrderedLogistic` keeps SB's raw 1:K codes: an
# integer response binds as the data hold it, any other is coded in emitted
# source against the levels 1:K.
#
# An `Ordinal` with explicit thresholds has no level table: its response is the
# category codes 1:(length(thresholds) + 1) themselves (`_brm_ordinal_codes`),
# so they bind as the data hold them. Coding them against the observed levels
# would renumber them whenever a lower category is unobserved.
_rk_value_codes_levels(entry) = !entry.explicit && (entry.head !== OrderedLogistic ||
    !(eltype(entry.raw) <: Integer) || eltype(entry.raw) === Bool)
function _rk_value_response(entry)
    entry.explicit && return entry.upper === nothing ?
        entry.prepared.response : entry.upper.below
    _rk_value_codes_levels(entry) ? entry.prepared.response : entry.raw
end

# A predictor declaration planned as a predictor of its own. A hyper-predictor
# statement (`log(sd(hsgp(x))) ~ ...`) is planned with the term it addresses.
_rk_own_predictor(op) = op.role === :predictor &&
    isnothing(_hyper_predictor_statement(op.expression))

Base.@nospecializeinfer function _brm_rk_value_plan(@nospecialize(brmi::BRMI),
        @nospecialize(program), @nospecialize(observations);
        @nospecialize(kernels=()), @nospecialize(submodels=()),
        @nospecialize(value_roots=()), @nospecialize(external_inputs=()))
    # Admission is independent of why this planner was selected: an earlier
    # deterministic assignment may already have required the value route.
    for observation in observations
        family = _brm_unwrapped_response_law(observation.rhs)
        family isa ExprColumn && getf(family) === MixtureModel || continue
        components = first(getargs(family))
        components isa Union{AbstractVector,Tuple} && !isempty(components) &&
            all(component -> component isa ExprColumn, components) || error(
            "RK backend: MixtureModel components must be a nonempty vector of distribution calls")
        _brm_check_heterogeneous_mixture(components; prefix="RK backend")
    end
    context = program.context
    leveled = _rk_value_leveled_responses(observations, context.data)
    implicit = Pair{Symbol,Any}[parameter for entry in values(leveled)
        for parameter in entry.prepared.parameters]
    prepared = _brm_prepare_model(brmi; program, additional_parameters=implicit,
        observation_overrides=Dict(key => (; distribution=_rk_value_leveled_law(entry),
            response=_rk_value_response(entry),
            modifier=entry.upper === nothing ? nothing : entry.upper.modifier,
            weight=entry.weight === nothing ? nothing : entry.weight.plan,
            missing_response=nothing) for (key, entry) in leveled))
    implicit_names = Set{Symbol}(first.(implicit))
    clashes = intersect(implicit_names,
        union(Set(op.name for op in program.operations), keys(context.data)))
    isempty(clashes) || error(
        "RK backend: implicit response parameter(s) " *
        "$(join(sort!(collect(clashes)), ", ")) collide with a model name; rename it")
    roots = Set{Symbol}(observation.key for observation in observations)
    union!(roots, value_roots)
    routes = (kernels..., submodels...)
    dependencies = Dict(op.name => op.dependencies for op in program.operations)
    for route in routes
        if route isa _RKPreparedKernelAssignment && haskey(dependencies, route.name)
            union!(roots, _rk_kernel_dependencies(route, dependencies[route.name]))
        else
            push!(roots, route.name)
            union!(roots, route.globals)
        end
    end
    # Scalars read only by a random-effect block's scale priors or Student-t
    # law are planned as on the formula route.
    # Every declaration is planned and emitted. Which of them the sampler fits
    # is RKPPL's activity analysis of the emitted program.
    referenced = Set{Symbol}(op.name for op in program.operations)
    union!(referenced, roots)
    program = _rk_with_ranef_prior_dependencies(brmi, program, referenced)
    prepared = _BRMPreparedModel(program,
        Tuple(p for p in _brm_statements(prepared.parameters) if p.name in referenced),
        prepared.predictors, prepared.assignments, prepared.observations)
    ordinary_assignments = Any[a for a in _brm_statements(prepared.assignments)
        if a.name in referenced]
    operations = Dict{Symbol,Any}(a.name => a for a in Any[ordinary_assignments..., routes...])
    assignments = Any[operations[name] for name in program.order if haskey(operations, name)]
    parameter_names = Set{Symbol}(p.name for p in _brm_statements(prepared.parameters))
    assignment_names = Set{Symbol}(a.name for a in assignments)
    # A prior reads a component's input as a value its caller computes, except a
    # data scalar: that it reads by name, as at model scope, so one program serves
    # every value and every member of a collection (user principle `0ikeidi`).
    union!(assignment_names, _rk_number_component_inputs() ? external_inputs :
        (input for input in external_inputs if !_rk_data_scalar(input, context.data)))
    consts = _rk_data_constants!(Dict{Symbol,Float64}(a.name => Float64(a.expression)
        for a in ordinary_assignments if a.expression isa Number), context.data)
    parameters = _rk_plan_parameters!(prepared, context.data, consts,
        Dict{Symbol,Symbol}(), parameter_names, assignment_names)
    vectors = _rk_plan_vector_parameters!(prepared, context.data, consts,
        Dict{Symbol,Symbol}(), parameter_names, assignment_names)
    predictor_order = Symbol[op.name for op in program.operations
        if _rk_own_predictor(op) && op.name in referenced &&
            !any(route -> route.name === op.name, routes)]
    columns = Dict{Symbol,AbstractVector}()
    derived = _RKDerivedSpec[]
    taken = union(Set(predictor_order), parameter_names, assignment_names,
        Set(v.name for v in vectors), implicit_names, Set(keys(context.data)))
    # The first implicit parameter is the threshold vector. A per-threshold
    # coefficient matrix is declared alongside its observation.
    for (key, entry) in leveled
        isempty(entry.prepared.parameters) && continue
        name, prior = first(entry.prepared.parameters)
        family = getf(prior) === _BRMThresholdPrior{true} ? :ordered_normal : :vector_normal
        push!(vectors, _rk_threshold_vector!(derived, columns, taken, key, entry.raw,
            name, family, only(getargs(prior)); ordered_logit=entry.head === OrderedLogistic))
    end
    components = _rk_predictor_components(brmi, context, predictor_order,
        columns, derived, taken, parameters)
    append!(vectors, components.vectors)
    # What priors read from data arrays, before the columns are copied below: a
    # design column a prior reads adds its fit-role copy to them.
    inputs = _rk_predictor_inputs(context.data, components.predictors, derived)
    prior_reads = _rk_prior_read_values!(derived, columns, inputs, taken, prepared,
        context.data, components.priors)
    # Regression columns each keep their own row axis. The PPL binder checks
    # their consumers; neither a subject nor a secondary axis is resized to y.
    value_columns = Dict{Symbol,Any}(columns)
    for route in routes
        merge!(value_columns, route.columns)
    end
    for key in referenced
        haskey(context.data, key) || continue
        haskey(value_columns, key) || (value_columns[key] = context.data[key])
    end
    obs = Tuple(o for o in _brm_statements(prepared.observations) if o.name in referenced)
    completions = _RKMissingValueSpec[]
    obs = map(obs) do original
        # An `mi()` response plans no weight; its law still reads `weighted`.
        original.missing_response === nothing ||
            !(original.distribution isa _BRMPreparedExpr &&
              original.distribution.callable === weighted) || error(
            "RK backend: response `$(original.name)` combines `mi()` with " *
            "`weighted(...)`; the reader route weights only fully observed responses")
        o = _rk_prepare_missing_value!(value_columns, taken, original, completions, derived, context)
        # Analytic weights fold into the law, so ask before they do.
        weighted_rows = o.weight !== nothing
        o = _rk_value_observation_weight(value_columns, o, o.weight)
        law = _rk_observation_law(o)
        if law isa _BRMPreparedExpr && law.callable === family_by
            _rk_check_family_by_response(o.name, law, o.response, value_columns)
        end
        layout = isempty(kernels) ? (; values=o.response, lengths=nothing) :
            _rk_observed_layout(o.response)
        !weighted_rows || layout.lengths === nothing || error(
            "RK backend: response `$(o.name)` holds one array per subject; " *
            "`weighted(...)` takes one weight per row of a flat response")
        cells = isempty(kernels) ? nothing :
            _rk_nested_kernel_cells(o, layout, kernels, value_columns, parameter_names)
        if cells !== nothing
            # One array per subject, observed per subject (RKPPL nested plates).
            _rk_validate_nested_bounds(o, o.response, context.data)
            value_columns[o.name] = o.response
            return _RKNestedObservation(o, cells, o.name)
        end
        modifier = _rk_kernel_response_modifier!(value_columns, taken, derived, o, layout)
        modifier === nothing ||
            _rk_validate_flat_bounds(modifier, o.name, layout.values, context.data)
        _rk_prepare_kernel_observed_values!(value_columns, taken, derived,
            o.name, layout, o.response; port=_rk_kernel_input_port(kernels, o.name))
        _BRMPreparedObservation(o.name, o.lhs, o.distribution, o.response,
            modifier, o.weight, o.missing_response)
    end
    for key in sort!(collect(keys(leveled)))
        entry = leveled[key]
        if entry.explicit && entry.upper !== nothing
            # Explicit thresholds: the upper codes are data as they stand.
            upper = entry.upper
            upper.coded in taken && error(
                "RK backend: `coarsened` response `$key` binds its upper codes as " *
                "`$(upper.coded)`, which the model already names; rename it")
            push!(taken, upper.coded)
            value_columns[upper.coded] = upper.codes
        end
        _rk_value_codes_levels(entry) || continue
        raw = _rk_ast_fresh_name(string(key, "_raw"), taken)
        value_columns[raw] = entry.raw
        if entry.head === OrderedLogistic
            # The prepared response validated these as integer codes in 1:K.
            push!(derived, _RKDerivedSpec(key, _rk_ast_dotted(:Int, raw), key))
            continue
        end
        levels = _rk_response_level_table!(derived, value_columns, taken, key, entry.raw)
        upper = entry.upper
        push!(derived, _RKDerivedSpec(key, Expr(:_rk_data_preparation,
            upper === nothing ? :brm_prepared_indices : :brm_prepared_indices_below,
            raw, levels), key))
        upper === nothing && continue
        upper_raw = _rk_ast_fresh_name(string(key, "_upper_raw"), taken)
        value_columns[upper_raw] = upper.labels
        upper.coded in taken && error(
            "RK backend: `coarsened` response `$key` codes its upper column as " *
            "`$(upper.coded)`, which the model already names; rename it")
        push!(taken, upper.coded)
        push!(derived, _RKDerivedSpec(upper.coded, Expr(:_rk_data_preparation,
            :brm_prepared_indices, upper_raw, levels), key))
    end
    regression = _RKStructuralPlan(_RKLikelihoodSpec[], components.predictors,
        components.priors, parameters, _RKAssignmentSpec[], derived, columns,
        0, components.buckets, vectors, components.r2d2_priors,
        components.horseshoe_priors, inputs, prior_reads, _rk_compared_levels(context))
    _RKValuePlan(regression, (assignments...,), obs, value_columns, Tuple(completions))
end

# An assignment is emitted by what it assigns: the node does not carry its
# expression's type (`_BRMPreparedAssignment`).
_rk_emit_value_assignment!(defs, statements, bindings, taken,
    assignment::_BRMPreparedAssignment) = _rk_emit_assigned!(defs, statements, bindings,
        taken, assignment.name, assignment.expression)
function _rk_emit_assigned!(defs, statements, bindings, taken, name::Symbol,
        @nospecialize(expression))
    push!(statements, Expr(:(=), name, _rk_value_expr!(bindings, expression, taken)))
end
# A model-scope `@scan` block (`_brm_parse_model_scan!`) is emitted once, as
# the RKPPL `@scan` it was written as, where its first carried array is
# assigned; RKPPL binds every array it carries as a graph value of that name
# (rkppl-use §5). Its calls are bound as a `@plate` cell's are.
function _rk_emit_assigned!(defs, statements, bindings, taken, name::Symbol,
        expression::_BRMPreparedExpr{typeof(_brm_scan_block)})
    body = first(expression.args)
    push!(statements, _rk_kernel_bind_calls(_brm_model_scan_source(body),
        _brm_inline_scope(body), bindings, taken; defs))
end
_rk_emit_assigned!(defs, statements, bindings, taken, name::Symbol,
    ::_BRMPreparedExpr{typeof(_brm_scan_carried)}) = statements

_rk_value_callee!(bindings, ::_BRMMatrixProduct, taken) = :*
_rk_value_callee!(bindings, ::Union{_BRMRowScale,typeof(_brm_dotted_product)}, taken) = :.*
function _rk_value_callee!(bindings, callable, taken)
    # Surface-owned heads use the same canonical names as the GLM emitter.
    # Distribution constructors also need an exact binding: a family outside
    # RKPPL's built-in vocabulary is resolved in the program's scope.
    if callable in _RK_ASSIGNMENT_CALLABLES
        return nameof(callable)
    end
    index = findfirst(pair -> last(pair) === callable, bindings)
    index === nothing || return first(bindings[index])
    if callable isa Type{<:Distribution}
        name = nameof(callable)
        if !any(pair -> first(pair) === name, bindings)
            # Keep native family spellings even when a prior uses the same
            # name. The binding also lets RKPPL resolve any additional law.
            push!(bindings, name => callable)
            return name
        end
    end
    # Named once the whole program exists (`_rk_name_callable_bindings`).
    name = _rk_ast_fresh_name(_RK_CALLABLE_PLACEHOLDER, taken)
    push!(bindings, name => callable)
    name
end

_rk_value_expr!(bindings, value, taken) = value
# Function arguments need the same named bindings as call heads; raw Julia
# function objects are not literals in the emitted RKPPL source.
_rk_value_expr!(bindings, value::Function, taken) =
    _rk_value_callee!(bindings, value, taken)
# The whole dimension of an index, `state[:, 1]`, as written.
_rk_value_expr!(bindings, ::Colon, taken) = :(:)
_rk_value_expr!(bindings, value::_BRMPreparedRef, taken) = value.name
# A `do` body passed to a call (`delay(I, past, 15) do d ... end`) stays a
# lambda in the program. Its calls are bound as in a `kernel(...) do` cell, so a
# callable it calls keeps its native source; the names it reads are the
# model's own values and the lambda's parameters.
function _rk_value_expr!(bindings, body::_BRMInlineBody, taken)
    lambda = _brm_inline_expr(body)
    Meta.isexpr(lambda, :->, 2) && isempty(_brm_inline_outputs(body)) || error(
        "RK backend: a function argument must be one `do` body or lambda; got $(body)")
    Expr(:->, lambda.args[1], _rk_kernel_bind_calls(lambda.args[2],
        _brm_inline_scope(body), bindings, taken))
end
_rk_value_expr!(bindings, @nospecialize(values::Tuple), taken) =
    Expr(:tuple, Any[_rk_value_expr!(bindings, value, taken) for value in _brm_operands(values)]...)
function _rk_broadcast_expr!(bindings, @nospecialize(call::_BRMBroadcastCall), args,
        @nospecialize(kwargs), taken)
    callee = haskey(_RK_DERIVED_MATH, call.f) ? _RK_DERIVED_MATH[call.f] :
        call.f === vcat && isempty(kwargs) ? :vcat :
        _rk_value_callee!(bindings, call.f, taken)
    expression = _rk_ast_dotted(callee, args...)
    isempty(kwargs) || pushfirst!(expression.args[2].args, Expr(:parameters,
        (Expr(:kw, key, value) for (key, value) in pairs(kwargs))...))
    expression
end
function _rk_value_expr!(bindings,
        @nospecialize(expression::_BRMPreparedExpr{<:_BRMBroadcastCall}), taken)
    lower(@nospecialize(arg)) = _rk_value_expr!(bindings, arg, taken)
    # A broadcast over plate cells is the dotted call the model wrote. Its
    # operands name the cells by now (`_rk_plate_cell_reads`).
    if _brm_is_cell_call(expression.callable)
        call = expression.callable
        call.f === identity && return lower(only(expression.args))
        call.head.column && return Expr(:call, _rk_value_callee!(bindings, broadcast, taken),
            nameof(call.f), (lower(arg) for arg in _brm_operands(expression.args))...)
        return _rk_value_expr!(bindings, _BRMPreparedExpr(expression.callable.f,
            expression.args, expression.kwargs), taken)
    end
    _rk_broadcast_expr!(bindings, expression.callable,
        Any[lower(arg) for arg in _brm_operands(expression.args)],
        _brm_map_operands(lower, expression.kwargs), taken)
end
# Julia's whole-array calls of the operators and math functions that RKBRMI
# differentiates: an integer power of a matrix, 0 or more, and a comparison.
# The others (`exp(M)`, `sqrt(M)`, `M ^ 0.5`, `M ^ -1`, `M / N`) run on LAPACK
# factorizations, for which the gradient RKBRMI takes with Enzyme has no
# derivative. Over data alone they are constants, which need none. `exponents`
# holds the names of a cell that are such an integer in every cell.
_rk_julia_call_differentiates(@nospecialize(f), args, exponents=()) =
    haskey(_RK_DERIVED_CMP, f) ||
    (f === (^) && length(args) == 2 && _rk_matrix_exponent(last(args), exponents)) ||
    # A cell's list of arrays `[a, b]` (`_brm_cell_list!`) holds them as they are.
    f === Base.vect
_rk_matrix_exponent(@nospecialize(_x), _exponents) = false
_rk_matrix_exponent(x::Integer, _exponents) = x >= 0
_rk_matrix_exponent(x::Symbol, exponents) = x in exponents
_rk_matrix_exponent(x::Expr, _exponents) = x.head === :brm_plate_index

# The first whole-array call of `x` that RKBRMI cannot differentiate, or `nothing`.
_rk_undifferentiable_call(@nospecialize(_x)) = nothing
function _rk_undifferentiable_call(
        @nospecialize(xs::Union{Tuple,AbstractVector{Any},AbstractVector{<:AbstractColumn}}))
    for x in (xs isa Tuple ? _brm_operands(xs) : xs)
        found = _rk_undifferentiable_call(x)
        isnothing(found) || return found
    end
    nothing
end
_rk_undifferentiable_call(x::NamedColumn) = nothing
function _rk_undifferentiable_call(@nospecialize(x::ExprColumn))
    found = _rk_undifferentiable_call(getargs(x))
    isnothing(found) || return found
    found = _rk_undifferentiable_call((getkwargs(x)...,))
    isnothing(found) || return found
    f = getf(x)
    f isa _BRMJuliaCall || return nothing
    _rk_julia_call_differentiates(f.f, getargs(x)) && return nothing
    all(arg -> !isnothing(_brm_data_value(arg)), _brm_operands(getargs(x))) && return nothing
    x
end

_brm_inline_params(body::_BRMInlineBody) = (signature = _brm_inline_expr(body).args[1];
    signature isa Symbol ? Any[signature] : signature.args)

# The cell's formals bound to a data column of integers of 0 or more.
function _rk_cell_exponents(body::_BRMInlineBody, inputs)
    natural(_input) = false
    natural(input::NamedColumn) = parent(input) isa DataColumn &&
        (values = parent(parent(input)); values isa AbstractVector{<:Integer} && all(>=(0), values))
    Set{Symbol}(param for (param, input) in zip(_brm_inline_params(body), inputs) if natural(input))
end

# The names of a `@plate` cell whose value depends on a sampled one, given the
# model's such names: its latents, the formals bound to a sampled value and
# what the cell computes from them. A recurrence reads names set further down,
# so the statements are walked until nothing is added.
function _rk_cell_sampled_names(body::_BRMInlineBody, inputs, sampled)
    params = _brm_inline_params(body)
    names = setdiff(sampled, params)
    for (param, input) in zip(params, inputs)
        isdisjoint(_brm_operation_references!(Set{Symbol}(), input), sampled) ||
            push!(names, param)
    end
    statements = _brm_plate_flat_statements(Any[_brm_inline_expr(body).args[2]])
    count = -1
    while count != length(names)
        count = length(names)
        for statement in statements
            target = _brm_cell_statement_key(statement, Symbol(""))
            target === Symbol("") && continue
            sampled_here = _brm_sampling_statement(statement) ? !(target in params) :
                !isdisjoint(_brm_cell_value_refs!(Set{Symbol}(), last(statement.args)), names)
            sampled_here && push!(names, target)
        end
    end
    names
end

# The model's names whose value depends on a sampled one: every `~` that is no
# observation, and what the model computes from such a name.
function _rk_sampled_names(entries)
    sampled = Set{Symbol}()
    for (key, op) in entries
        op isa NamedColumn && parent(op) isa ExprColumn || continue
        backing = parent(op)
        if _brm_is_plate_declaration(backing)
            law = last(getargs(backing, 2))
            body = first(getargs(law))
            names = _rk_cell_sampled_names(body, Base.tail(getargs(law)), sampled)
            outputs = _brm_inline_outputs(body)
            union!(sampled, intersect(names, outputs))
            # The last output is the cell's result, which the cell leaves unnamed.
            result = last(_brm_plate_flat_statements(Any[_brm_inline_expr(body).args[2]]))
            isdisjoint(_brm_cell_value_refs!(Set{Symbol}(), result), names) ||
                push!(sampled, isempty(outputs) ? key : last(outputs))
        elseif getf(backing) === assign
            isdisjoint(_brm_operation_references!(Set{Symbol}(), last(getargs(backing))), sampled) ||
                push!(sampled, key)
        elseif getf(backing) === (~) && _brm_operation_role(backing) !== :observation
            push!(sampled, key)
        end
    end
    sampled
end

# The first whole-array call of a cell's statement that reads one of `names`
# and that RKBRMI cannot differentiate, or `nothing`. The cell reader marked
# the calls (`_brm_julia_body`).
_rk_undifferentiable_call(_x, _names, _exponents) = nothing
function _rk_undifferentiable_call(x::Expr, names, exponents)
    for arg in x.args
        found = _rk_undifferentiable_call(arg, names, exponents)
        isnothing(found) || return found
    end
    Meta.isexpr(x, :call) && first(x.args) isa _BRMJuliaCall || return nothing
    _rk_julia_call_differentiates(first(x.args).f, x.args[2:end], exponents) && return nothing
    isdisjoint(_brm_cell_value_refs!(Set{Symbol}(), x), names) ? nothing : x
end

function _rk_refuse_undifferentiable(call, where, f, dotted)
    throw(ArgumentError(
        "RKBRMI: `$call` ($where) is Julia's " *
        "`$(_brm_julia_name(f))` of a whole array that depends on a sampled value, " *
        "and RKBRMI has no derivative for that call. Write `$dotted` for one value " *
        "per entry, or compute the call from data alone."))
end

"""
    _rk_julia_calls_differentiate(brmi) -> BRMI

Refuse, when RKBRMI is built, a whole-array call over a sampled value that
RKBRMI has no derivative for (`exp` of a sampled matrix, a quotient of
matrices). Model code follows Julia on both backends; where a backend cannot
run Julia's meaning it says so here and never reads the call another way (user
decision
`BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`).
"""
Base.@nospecializeinfer function _rk_julia_calls_differentiate(@nospecialize(brmi::BRMI))
    entries = _brm_operation_entries(brmi)
    sampled = nothing
    for (key, op) in entries
        op isa NamedColumn && parent(op) isa ExprColumn || continue
        backing = parent(op)
        if _brm_is_plate_declaration(backing)
            law = last(getargs(backing, 2))
            body = first(getargs(law))
            isnothing(body.julia) && continue
            isnothing(sampled) && (sampled = _rk_sampled_names(entries))
            inputs = Base.tail(getargs(law))
            names = _rk_cell_sampled_names(body, inputs, sampled)
            exponents = _rk_cell_exponents(body, inputs)
            for statement in _brm_plate_flat_statements(Any[body.julia.args[2]])
                call = _rk_undifferentiable_call(statement, names, exponents)
                isnothing(call) && continue
                plain = _brm_cell_unmarked(call)
                _rk_refuse_undifferentiable(_brm_cell_text(plain),
                    "statement `$(_brm_cell_statement_key(statement, key))` of a `@plate` cell",
                    first(call.args).f, _brm_cell_text(_brm_cell_dotted(plain)))
            end
            continue
        end
        call = _rk_undifferentiable_call(backing)
        isnothing(call) && continue
        f = getf(call).f
        _rk_refuse_undifferentiable(sprint(_show_bare, call), "statement `$key`", f,
            sprint(_show_bare, _brm_spelled_column(f, getargs(call), getkwargs(call), _BRM_DOTTED)))
    end
    brmi
end

function _rk_value_expr!(bindings, @nospecialize(expression::_BRMPreparedExpr), taken)
    statistic = _rk_distribution_statistic!(
        x -> _rk_value_expr!(bindings, x, taken), bindings, expression.callable,
        expression.args, expression.kwargs, taken, nothing)
    statistic === nothing || return statistic
    operands = _brm_operands(expression.args)
    expression.callable === getindex && (operands = _rk_end_positions(operands))
    args = Any[_rk_value_expr!(bindings, arg, taken) for arg in operands]
    expression.callable === getindex && return Expr(:ref, args...)
    expression.callable === _rk_range && return Expr(:call, :(:), args...)
    # `censored_pmf(family_by(code, D1, …, DK); …)`: lazy conditional over only
    # the K authored `_cd_pmf_<family>` branches (`src/sb_censored_delays.jl`).
    if expression.callable === _brm_censored_pmf_select
        code, branches = first(args), args[2:end]
        return foldr(((k, branch), rest) -> Expr(:if, Expr(:call, :(==), code, k), branch, rest),
            collect(enumerate(branches))[1:end-1]; init=last(branches))
    end
    # A component's returned field is a local of its call (`kin.label`).
    expression.callable === _brm_component_field && return Expr(:., args...)
    # Julia's vector of the entries, whatever they are: `[a, b]` of two vectors
    # holds those two vectors. One short vector per row is `vcat.(a, b)`.
    expression.callable === Base.vect && return Expr(:vect, args...)
    expression.callable === _brm_row_list && return _rk_ast_dotted(:vcat, args...)
    # An operator or math function Julia applies to whole arrays (`M ^ 2`,
    # `exp(M)`, `v / w`) is that call, undotted.
    if expression.callable isa _BRMJuliaCall && isempty(expression.kwargs)
        inner = expression.callable.f
        return Expr(:call, get(_RK_DERIVED_MATH, inner, nameof(inner)), args...)
    end
    # The plain node of an operator or math function is its entrywise call,
    # which RKPPL source states with a dot (`_brm_is_elementwise_builtin`);
    # reductions and authored whole-array calls keep their own Julia semantics
    # and exact callable bindings.
    if isempty(expression.kwargs)
        # Unary negation is entrywise too: the broadcast `(-).(x)`, which fuses
        # with the dotted calls around it, so `exp.((-).(exp.(v)))` computes
        # `exp(-exp(v[i]))` per entry and its derivative sees the composition.
        # As `-x` it was an array of its own, and the derivative was NaN where
        # `exp(v)` overflows (test/rk_fused_negation.jl). RKPPL admits the
        # dotted operator spelling below, `.-`, as subtraction only.
        expression.callable === (-) && length(args) == 1 &&
            return _rk_ast_dotted(:-, only(args))
        if haskey(_RK_DERIVED_BINOPS, expression.callable)
            return Expr(:call, _RK_DERIVED_BINOPS[expression.callable], args...)
        elseif haskey(_RK_DERIVED_CMP, expression.callable)
            return Expr(:call, _RK_DERIVED_CMP[expression.callable], args...)
        elseif haskey(_RK_DERIVED_MATH, expression.callable)
            return _rk_ast_dotted(_RK_DERIVED_MATH[expression.callable], args...)
        end
    end
    callee = _rk_value_callee!(bindings, expression.callable, taken)
    call = Expr(:call, callee, args...)
    if !isempty(expression.kwargs)
        kws = Any[Expr(:kw, key, _rk_value_expr!(bindings, value, taken))
            for (key, value) in zip(fieldnames(typeof(expression.kwargs)),
                _brm_operands(expression.kwargs))]
        insert!(call.args, 2, Expr(:parameters, kws...))
    end
    call
end

# A formula-level `weighted(family, fweights(n))` or `weights(w)` observation
# on the reader route scales each row's log density by its weight, as the
# regression route does (`_rk_plan_response_spec`): the base family is
# observed, and the checked weight column binds unchanged under its own name,
# so a replay design rebinds it like any other data input. Analytic weights
# (`aweights(k)`) change a Normal's scale rather than its density's power: the
# row's law is `Normal(m, s ./ sqrt.(k))`, as SBBRMI and an in-cell
# `aweights` read it (`_brm_cell_typed_weight`), with the weight column a
# row-aligned data input of that law.
_rk_value_observation_weight(columns, observation, ::Nothing) = observation
_rk_value_observation_weight(columns, observation, ::_BRMPreparedRef) = observation
function _rk_value_observation_weight(columns, observation,
        weight::_BRMObservationWeightPlan)
    weight.kind in (:frequency, :power, :analytic) || error(
        "RK backend: response `$(observation.name)` weights are $(weight.kind); " *
        "RKBRMI admits frequency (`fweights`), power (`weights`) and Normal " *
        "precision (`aweights`) weights")
    law = observation.distribution
    law isa _BRMPreparedExpr && law.callable === weighted || error(
        "RK backend: internal: weighted response `$(observation.name)` has no " *
        "`weighted(...)` law")
    bound = get(columns, weight.source, nothing)
    bound === nothing || isequal(bound, weight.column) || error(
        "RK backend: internal: weight column `$(weight.source)` of response " *
        "`$(observation.name)` is bound to other values")
    columns[weight.source] = weight.column
    weight.kind === :analytic && return _BRMPreparedObservation(observation.name,
        observation.lhs, _rk_value_precision_law(observation.name, first(law.args),
            _BRMPreparedRef(weight.source, :observation)),
        observation.response, observation.modifier, nothing,
        observation.missing_response)
    _BRMPreparedObservation(observation.name, observation.lhs, first(law.args),
        observation.response, observation.modifier,
        _BRMPreparedRef(weight.source, :whole), observation.missing_response)
end

# `Normal(m, s)` under `aweights(k)`: `Normal(m, s ./ sqrt.(k))`, with the
# constructor defaults (`m = 0`, `s = 1`) for omitted arguments.
function _rk_value_precision_law(name::Symbol, base, weight::_BRMPreparedRef)
    normal = base isa _BRMPreparedExpr && (base.callable === Normal ||
        base.callable isa _BRMBroadcastCall && base.callable.f === Normal)
    normal || error(
        "RK backend: response `$name` analytic weights `aweights(...)` support " *
        "only Normal observations, as SBBRMI's do")
    isempty(base.kwargs) && length(base.args) <= 2 || error(
        "RK backend: response `$name` `Normal` takes at most a location and a " *
        "scale under `aweights(...)`")
    location = length(base.args) >= 1 ? base.args[1] : 0.0
    scale = length(base.args) == 2 ? base.args[2] : 1.0
    precision = _BRMPreparedExpr(/, (scale, _BRMPreparedExpr(sqrt, (weight,), (;))), (;))
    _BRMPreparedExpr(base.callable, (location, precision), (;))
end

# An in-cell `weighted(family, weight, args...)` observation keeps RKPPL's
# power-likelihood wrapper outermost over its row-aligned weight reader.
_rk_weighted_observation(base, ::Nothing, bindings, taken) = base
_rk_weighted_observation(base, weight::_BRMPreparedRef, bindings, taken) =
    _rk_ast_dotted(:weighted, base, _rk_value_expr!(bindings, weight, taken))

# The other indexed outputs (`conc[i] = …` beside the collected one) each
# kernel collects as graph values of their own names. A name another model
# value holds (`_rk_plan_taken`: a data column, a derived value, an assignment,
# a parameter or predictor; or a kernel's cells), or that two cells write,
# stays a cell value: SBBRMI's descriptor likewise leaves it ambiguous rather
# than picking one.
function _rk_kernel_output_names(plan::_RKValuePlan)
    kernels = [a for a in _brm_statements(plan.assignments) if a isa _RKPreparedKernelAssignment]
    held = union!(_rk_plan_taken(plan), (kernel.cells for kernel in kernels))
    writers = Dict{Symbol,Int}()
    for kernel in kernels, output in kernel.outputs
        writers[output] = get(writers, output, 0) + 1
    end
    Dict{Symbol,Tuple{Vararg{Symbol}}}(kernel.name => Tuple(output
        for output in kernel.outputs if writers[output] == 1 && !(output in held))
        for kernel in kernels)
end

function _rk_emit_ast(plan::_RKValuePlan; coordinates=nothing, cell_sources=nothing,
        documentation=(), collection_cell=false, literal_hsgp_levels=(;),
        laws=_rk_default_laws())
    documentation_owners = _brm_documentation_owners(documentation)
    reserved = Set{Symbol}(keys(plan.columns))
    union!(reserved, (first(binding) for binding in _rk_extent_bindings(plan)))
    union!(reserved, (a.name for a in _brm_statements(plan.assignments)))
    kernel_cells = Set{Symbol}(a.cells for a in _brm_statements(plan.assignments)
        if a isa _RKPreparedKernelAssignment)
    union!(reserved, kernel_cells)
    kernel_outputs = _rk_kernel_output_names(plan)
    union!(reserved, Iterators.flatten(values(kernel_outputs)))
    lone_intercepts = Dict{Symbol,Any}()
    # Earlier law eras kept a collection cell's blocks non-centred.
    collection_cell && _rk_law_spelling() < 7 && (laws = nothing)
    regression = _rk_emit_ast(plan.regression, false; values=true, reserved,
        coordinates, lone_intercepts, collection_cell, literal_hsgp_levels, laws)
    stmts = copy(regression.main.args)
    defs = copy(regression.defs)
    bindings = copy(regression.bindings)
    observations = Dict(completion.source => completion.observed for completion in plan.completions)
    stmts = map(statement -> _rk_observed_anchor_source(statement, observations), stmts)
    defs = map(definition -> _rk_observed_anchor_source(definition, observations), defs)
    program_laws = Dict{Symbol,Any}(name => _RKLawOverlay(Any[_rk_observed_anchor_source(statement, observations)
        for statement in overlay.statements]) for (name, overlay) in regression.laws)
    taken = Set{Symbol}(keys(plan.columns))
    union!(taken, (first(binding) for binding in _rk_extent_bindings(plan)))
    union!(taken, first.(bindings), (a.name for a in _brm_statements(plan.assignments)), kernel_cells,
        (p.name for p in plan.regression.parameters),
        (p.name for p in plan.regression.predictors),
        Iterators.flatten(values(kernel_outputs)))
    hoisted = _rk_nested_kernel_arguments(plan, bindings, taken)
    # Each plate output's per-cell graph value, for model-scope reads by cell,
    # and that of each assignment computed from one by cell.
    cells = Dict{Symbol,Symbol}()
    computed = Dict{Symbol,Vector{Symbol}}()
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedKernelAssignment
            _rk_emit_value_assignment!(defs, stmts, bindings, taken, assignment;
                arguments=get(hoisted.kernels, assignment.name, nothing), coordinates,
                graph_outputs=kernel_outputs[assignment.name], cell_sources=cells,
                omitted=hoisted.omitted,
                scalar_parameters=Set(p.name for p in plan.regression.parameters
                    if p.dimension === nothing && p.family !== :LKJCovarianceFactor),
                laws=laws === nothing ? nothing : program_laws,
                documentation=get(documentation_owners, assignment.name, ()))
            _rk_plate_output_cells!(cells, stmts, assignment, kernel_outputs[assignment.name])
        elseif _rk_computes_cells(assignment)
            _rk_emit_computed_cells!(defs, stmts, bindings, taken, assignment, cells, computed)
        else
            _rk_emit_value_assignment!(defs, stmts, bindings, taken,
                _rk_plate_cell_reads(assignment, cells);
                (assignment isa _RKPreparedSubmodelAssignment ?
                    (; laws=laws === nothing ? nothing : program_laws) : (;))...)
        end
        # A downstream submodel provider owns the declarations scoped under
        # its target; the transport pairs them with the SB declaration's.
        assignment isa _RKPreparedSubmodelAssignment &&
            _rk_coordinate_record!(coordinates, (; kind=:submodel,
                target=assignment.name, component=assignment.component))
    end
    cell_sources === nothing || merge!(cell_sources, cells)
    _rk_offset_scalar_cells!(defs, stmts, taken, plan, cells, computed)
    _rk_offset_scalar_reductions!(defs, stmts, bindings, taken, plan, cells)
    for completion in plan.completions
        parts = _rk_emit_missing_value!(defs, stmts, bindings, taken, completion;
            collection_cell, laws=laws === nothing ? nothing : program_laws)
        # `declaration` holds the completion's sampled coordinates: the missing
        # values, or their standardized draws when non-centered; with group
        # totals, the free entries and the grouped entries' shares. A part that
        # holds no coordinate (no free entry, or only groups of one entry)
        # files no record. A standardized part names its location, scale and
        # value (`standardized`), all scoped under the completion, and its law.
        parts === nothing && continue
        for (k, part) in enumerate(parts)
            shares = completion.totals !== nothing && k == length(parts)
            t = completion.totals
            t === nothing || isempty(plan.columns[shares ? t.coordinates : t.free_rows]) &&
                continue
            scoped(name) = Symbol(completion.source, ".", name)
            standardized = part.standardized === nothing ? nothing :
                (; map(scoped, part.standardized)..., part.law)
            _rk_coordinate_record!(coordinates,
                (; kind=:missing_value, target=completion.source,
                   declaration=scoped(part.sampled),
                   noncentered=shares ? completion.noncentered :
                       _rk_mi_free_noncentered(completion),
                   bijection=shares ? :shares : nothing, standardized,
                   carrier=haskey(part, :carrier) ? scoped(part.carrier) : nothing))
        end
    end
    for observation in _brm_statements(plan.observations)
        # Observed in its kernel's plate cell.
        observation isa _RKScanObservation && continue
        modifier = observation.modifier
        distribution = modifier === nothing ? observation.distribution :
            _brm_prepare_expr(modifier.base)
        distribution isa _BRMPreparedExpr || error(
            "RK backend: response `$(observation.name)` needs a distribution call")
        # This call is the observation constructor, including caller-owned
        # families. Only its arguments can be whole-value reads of cells;
        # rewriting the constructor itself loses its identity and arguments.
        distribution = _rk_plate_cell_arguments(distribution, cells,
            read -> _rk_plate_cell_value!(stmts, bindings, taken, read))
        isempty(distribution.kwargs) || distribution.callable === Ordinal || error(
            "RK backend: response `$(observation.name)` distribution keywords are unsupported")
        observation isa _RKNestedObservation && ((observation, distribution) =
            _rk_nested_observation_reads(observation, distribution, hoisted.reads))
        observation = _rk_observation_input_cells(observation, cells)
        distribution = _rk_align_kernel_observation_arguments!(defs, stmts, bindings, taken,
            plan, observation, distribution)
        # `family_by`: each row observed by the law its code selects (rk_family_by.jl).
        if distribution.callable === family_by
            push!(stmts, _rk_observation_statement(observation,
                _rk_family_by_observation!(defs, bindings, taken, observation, distribution,
                    modifier), taken))
            continue
        end
        _rk_emit_observation_source!(defs, stmts, bindings, taken,
            observation, distribution, plan.columns[observation.name]) && continue
        joint = observation isa _RKNestedObservation &&
            _rk_joint_observation(distribution.callable)
        base = joint ? _rk_ast_value_call(distribution.callable, distribution,
            bindings, taken; joint=true) :
            _rk_ast_value_distribution!(stmts, distribution.callable, observation,
                distribution, bindings, taken, plan.regression.vector_parameters;
                coordinates, definitions=defs)
        if modifier !== nothing
            lower = modifier.lower === nothing ? -Inf :
                _rk_value_expr!(bindings, _brm_prepare_expr(modifier.lower), taken)
            upper = modifier.upper === nothing ? Inf :
                _rk_value_expr!(bindings, _brm_prepare_expr(modifier.upper), taken)
            base = _rk_ast_response_modifier(base, modifier.kind, lower, upper)
        end
        base = _rk_weighted_observation(base, observation.weight, bindings, taken)
        push!(stmts, _rk_observation_statement(observation, base, taken; joint))
    end
    # Raw expressions inside authored cells can select a shared producer on
    # a different axis. Formula-level reads were lowered above; lower these
    # captures before ordering so the dependency is the complete cell array.
    select_cell(name, index) = Expr(:ref, cells[name], index)
    select_cell(name) = cells[name]
    stmts = Any[_brm_plate_cell_refs(select_cell, stmt, keys(cells)) for stmt in stmts]
    stmts = _rk_ordered_statements(stmts, defs, plan)
    emitted = _rk_scalar_lone_intercepts(
        _rk_source_program(defs, Expr(:block, stmts...), bindings, taken;
            reusable_code=regression.reusable_code, laws=program_laws),
        lone_intercepts)
    # A cell observation is emitted outside its value plate. Its prepared
    # record supplies both the cell-local parameter and the response source.
    docs = collect(documentation)
    documentation_paths = _brm_documentation_index(documentation)
    for kernel in _brm_statements(plan.assignments)
        kernel isa _RKPreparedKernelAssignment || continue
        for observation in kernel.observations,
                (_, doc) in get(documentation_paths, (kernel.name, observation.param), ())
            push!(docs, BRMDocumentation((observation.source,), observation.source,
                doc.markdown, doc.statement, doc.file, doc.line))
        end
    end
    _rk_documented_program(emitted, docs)
end
