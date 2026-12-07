# Posterior-preserving sum-to-zero (S2Z) planner and SBBRMI emission.
#
# Opt-in per grouping factor via `SBBRMI(...; s2z_groups=[:g], s2z_rho=...)`.
# For one ordinary exchangeable Gaussian random-effect block with matching
# population design, this emits Sean's brms PR #1919 construction: J-1 free
# orthonormal contrast coordinates per coefficient with a fixed projected
# partial map (`rho` data), exact Gaussian marginalization of the omitted
# block means into the population coefficients (`theta`), and generated
# recovery quantities. See `research/s2z_design/README.md` for the staged
# design and `src/s2z_kernel.jl` for the shared pure-Julia geometry.
#
# First scope (fail-closed outside it): scalar independent blocks
# (`zero_correlation || single column`), one S2Z grouping per predictor,
# J >= 2 levels, fully matched square population design, Flat/Normal
# population priors (no Student-t mixture yet), fixed scalar or per-coefficient
# `rho`, no shared `|ID|` buckets (a bucket only this block uses is claimed,
# its `sd(...)` prior kept), no stratified/cv/centered/totals overlap.
# The predictor's other groupings (crossed or nested, `|ID|` buckets included)
# and its direct terms (`hsgp`, categorical blocks, `mo`, offsets, ...) stay
# ordinary additive terms: `X*beta + Z*b = X*theta + Z*r` holds whatever else
# the linear predictor adds, so the S2Z block alone is reparameterised.
#
# `s2z_coordinates=:groups` samples J group coordinates per coefficient instead
# of the J-1 contrasts: `s_j ~ N(0, tau^(2 c_j))`, `w = s ./ tau.^c` and
# `delta = tau * (w - mean(w))`. This is Sean's projected per-group map plus one
# auxiliary dimension along the direction the projection removes: `mean(w)` is
# an independent N(0, 1/J) that never reaches the likelihood, so the collapsed
# posterior is unchanged. Every group is then an independent scalar cell, which
# is what per-group WarmupHMC centering needs. `s2z_rho` holds the per-group
# power-interpolation centeredness `c` here (0 = noncentered, 1 = centered).

const _SB_S2Z_PLANS_KEY = :__brm_s2z_plans__

# Compile-time information only. Numerical design, prior and weight constants
# live in model data; descriptors/replay use the same binding record.
"""
Fitted design, prior and coordinate identities for one S2Z block.

`population` is the sampled `theta` (the population coefficients with the
block means integrated in), `recovered` the block means `μ` and `coefficients`
the conventional population coefficients `theta - B μ`, both recovered in
generated quantities, indexed like `population_columns`. `effects` are the
conventional per-level effects `r + μ`.
"""
struct S2ZEffectBlock
    predictor::Symbol
    group::Symbol
    binding::Symbol
    scales::Symbol
    population::Symbol
    deviations::Symbol
    recovered::Symbol
    effects::Symbol
    coefficients::Symbol
    group_index::Symbol
    group_count::Symbol
    columns::Tuple
    population_columns::Tuple
    B::Matrix{Float64}
    location::Vector{Float64}
    precision::Vector{Float64}
    rho::Matrix{Float64}
    design::Matrix{Float64}
    coordinates::Symbol
end

"""Return the S2Z blocks selected during model construction."""
s2z_effect_blocks(model) = sort!(
    [b.s2z for b in values(model.bindings) if hasproperty(b, :s2z)];
    by=b->String(b.predictor))

function _s2z_resolve_rho(rho, J::Int, K::Int, group::Symbol;
                          coordinates::Symbol=:contrasts)
    isnothing(rho) && coordinates === :groups && (rho = 0.0)
    isnothing(rho) && throw(ArgumentError(
        "S2Z block `$group`: pass explicit `s2z_rho` (no public default yet); " *
        "a scalar in [0,1], one weight per coefficient, a J-by-K matrix, or " *
        "`predictor => weights` pairs"))
    weights = rho isa Real ? fill(Float64(rho), J, K) :
        rho isa AbstractVector ? repeat(reshape(collect(Float64, rho), 1, :), J, 1) :
        rho isa AbstractMatrix ? collect(Float64, rho) :
        throw(ArgumentError(
            "S2Z block `$group`: `s2z_rho` must be a scalar, a vector with " *
            "one weight per coefficient, or a J-by-K matrix"))
    size(weights) == (J, K) || throw(ArgumentError(
        "S2Z block `$group`: `s2z_rho` has size $(size(weights)) but the " *
        "block has J = $J groups and K = $K coefficients"))
    all(w -> isfinite(w) && 0 <= w <= 1, weights) || throw(ArgumentError(
        "S2Z block `$group`: centering weights must lie in [0,1]"))
    weights
end

# `s2z_rho` for one predictor's block. A collection of `predictor => weights`
# pairs gives every S2Z predictor its own weights, so predictors on one
# grouping can differ in their coefficients; any other value applies to every
# predictor. A predictor the pairs do not name gets `nothing`.
const _S2ZPredictorWeights = Union{Tuple{Vararg{Pair}},AbstractVector{<:Pair}}
_s2z_predictor_rho(rho, _predictor::Symbol) = rho
_s2z_predictor_rho(rho::Pair, predictor::Symbol) = _s2z_predictor_rho((rho,), predictor)
function _s2z_predictor_rho(rho::_S2ZPredictorWeights, predictor::Symbol)
    i = findfirst(p -> first(p) === predictor, rho)
    isnothing(i) ? nothing : last(rho[i])
end

# Per-predictor weights name exactly the predictors with an S2Z block: every
# sampled one, and no other.
_s2z_check_predictor_rho(_rho, _with_block, _sampled) = nothing
_s2z_check_predictor_rho(rho::Pair, with_block, sampled) =
    _s2z_check_predictor_rho((rho,), with_block, sampled)
function _s2z_check_predictor_rho(rho::_S2ZPredictorWeights, with_block, sampled)
    names = Any[first(p) for p in rho]
    all(n -> n isa Symbol, names) || throw(ArgumentError(
        "`s2z_rho` pairs must be `predictor => weights` with Symbol predictor names; got $(repr(rho))"))
    allunique(names) || throw(ArgumentError(
        "`s2z_rho` names a predictor more than once: $(repr(rho))"))
    unknown = setdiff(names, with_block)
    isempty(unknown) || throw(ArgumentError(
        "`s2z_rho` names $(join(("`$n`" for n in unknown), ", ")), which " *
        "$(length(unknown) == 1 ? "has" : "have") no block on the S2Z grouping(s); " *
        "S2Z predictors: $(join(("`$n`" for n in sort!(collect(with_block); by=string)), ", "))"))
    unnamed = setdiff(sampled, names)
    isempty(unnamed) || throw(ArgumentError(
        "`s2z_rho` gives no weights for $(join(("`$n`" for n in sort!(collect(unnamed); by=string)), ", ")); " *
        "add `predictor => weights` for every S2Z predictor"))
    nothing
end

# The grouping factor a declaration's block is indexed by; a multi-membership
# block spans several columns and is never a sum-to-zero candidate.
_s2z_declaration_group(d) = d.raw_group isa MultiMembershipTerm ? nothing :
    name(d.descriptor isa Tuple ? first(d.descriptor) : d.descriptor)

# Whether ranef term `t` belongs to the S2Z block of `group`: an unstratified
# `(… | group)` declaration, its claimed `|ID|`, or one `g__nocor__k` margin of
# its `(… || group)` split (every other declaration of `group` was refused).
function _s2z_owns_term(t, group::Symbol)
    _, _, desc = _sb_ranef_parts(t)
    desc isa NamedColumn || return false
    g = String(name(desc))
    nocor = match(_RANEF_NOCOR_RE, g)
    (isnothing(nocor) ? g : only(nocor.captures)) == String(group)
end

function _sb_s2z_plan(brmi, prepared, predictor, overrides, rho, requested;
                      buckets=Dict(), sd_overrides=Dict(), ranef_r2d2_overrides=Dict(),
                      cv_groups, centered_groups, coordinates::Symbol=:contrasts)
    target = predictor.name
    declarations = filter(d -> d.predictor === target, prepared.context.group_declarations)
    selected = unique(g for g in map(_s2z_declaration_group, declarations)
                      if !isnothing(g) && g in requested)
    isempty(selected) && return nothing
    group = nothing
    try
        length(selected) == 1 || throw(ArgumentError(
            "several sum-to-zero groupings ($(join(selected, ", "))) on one predictor"))
        group = only(selected)
        own = filter(d -> _s2z_declaration_group(d) === group, declarations)
        any(d -> d.descriptor isa Tuple, own) && throw(ArgumentError("stratified blocks"))
        any(d -> !isnothing(_brm_declaration_level_cor(d)), own) && throw(ArgumentError(
            "correlated levels (`gr(...; cor=...)`): a sum-to-zero contrast basis " *
            "over level-correlated effects is not implemented"))
        plans = _brm_simple_random_effect_plans(brmi, target, prepared.context;
            select=d -> _s2z_declaration_group(d) === group)
        isnothing(plans) && throw(ArgumentError("unresolved random-effect plans"))
        all(p -> p.zero_correlation || length(p.columns) == 1, plans) ||
            throw(ArgumentError("correlated block (write `||` or one column per term; " *
                "a categorical term's contrasts stay one correlated block inside `||`)"))
        group in cv_groups && throw(ArgumentError("`cv_groups` overlap"))
        group in centered_groups && throw(ArgumentError("`centered_groups` overlap"))
        J = length(first(plans).levels)
        J >= 2 || throw(ArgumentError("J = 1 level (no contrast coordinates)"))
        pop, ran, direct = Any[], Any[], Any[]
        foreach(t -> _sb_classify_term!(t, pop, ran, direct), _sb_terms(predictor.expression))
        design = _brm_grouped_population_design(target, Tuple(pop), prepared.context, group)
        isnothing(design) && throw(ArgumentError(
            "a population term outside the shared design surface"))
        isempty(design.columns) && throw(ArgumentError(
            "no population coefficient to integrate the block mean into (as in " *
            "`0 + (1 | $group)`); add the matching population term, such as `1`"))
        isempty(design.fixed_terms) || throw(ArgumentError(
            "fixed `offset(...)` terms in the population design"))
        columns = Tuple(c for p in plans for c in p.columns)
        all(c -> isnothing(c.preprocess) || c.preprocess.kind === :protect, columns) ||
            throw(ArgumentError("transformed random-effect columns"))
        length(unique(c.label for c in columns)) == length(columns) ||
            throw(ArgumentError("duplicate random-effect columns"))
        K = length(columns)
        maps = [_sb_total_basis_map((column,), columns) for column in design.columns]
        all_priors = _sb_pop_effect_overrides(overrides, target)
        isnothing(all_priors) && (all_priors = fill(nothing, length(design.columns)))
        infos = map(_sb_total_population_prior, all_priors)
        any(i -> !isnothing(maps[i]) && isnothing(infos[i]), eachindex(maps)) &&
            throw(ArgumentError("unsupported population prior (it must be Normal or Flat, " *
                "with a positive scale and finite arguments that read only numbers and data)"))
        any(i -> !isnothing(maps[i]) && !isnothing(infos[i]) && !isnothing(infos[i].nu),
            eachindex(maps)) && throw(ArgumentError(
                "Student-t population prior (mixture support follows in a later slice)"))
        absorbed = findall(i -> !isnothing(maps[i]) && !isnothing(infos[i]), eachindex(maps))
        length(absorbed) == K || throw(ArgumentError(
            "population design does not fully match the $K random-effect columns"))
        A = hcat((maps[i] for i in absorbed)...)
        rank(A) == K || throw(ArgumentError("rank-deficient population/group design map"))
        # X * B = Z with B = inv(A): the omitted-mean shift of each theta.
        B = Matrix(inv(A))
        Z = hcat([collect(Float64, c.values) for c in columns]...)
        N = size(Z, 1)
        X = hcat([begin
            col = design.columns[i]
            isnothing(col.source) ? ones(Float64, N) : collect(Float64, col.values)
        end for i in absorbed]...)
        size(X, 1) == N || throw(ArgumentError("population/group row mismatch"))
        resid = maximum(abs.(X * B - Z)) / (1 + maximum(abs.(Z)))
        resid < 1e-8 || throw(ArgumentError(
            "population/group design identity fails numerically (residual $resid)"))
        remaining = setdiff(collect(eachindex(maps)), absorbed)
        frozen = _sb_frozen_preproc_entry(prepared.context.data, Symbol(:s2z_B_, target),
                                          :total_basis, target)
        isnothing(frozen) || (B = copy(frozen.const_))
        prior_info = infos[absorbed]
        scale_priors = Any[]
        # `|ID|` buckets this block claims; emission drops them from the
        # shared-bucket prepass, as for exact totals. Each column keeps its
        # bucket's `|ID|` (or `nothing`), so readers still address it by `id`.
        claimed = Any[]
        column_ids = Any[]
        for plan in plans
            append!(column_ids, fill(plan.id, length(plan.columns)))
            if isnothing(plan.id)
                for c in plan.columns
                    push!(scale_priors, isnothing(c.source) ? ExprColumn(LogNormal, 0., 1.) : nothing)
                end
                continue
            end
            keys_ = [key for (key, bucket) in buckets if first(key) === plan.id &&
                     any(entry -> first(entry) === target, bucket.per_target)]
            length(keys_) == 1 || throw(ArgumentError("unresolved `|$(plan.id)|` bucket"))
            key = only(keys_)
            length(buckets[key].per_target) == 1 || throw(ArgumentError(
                "shared `|$(plan.id)|` bucket (it also serves another block)"))
            haskey(ranef_r2d2_overrides, key) && throw(ArgumentError(
                "`|$(plan.id)|` carries an R2D2 scale decomposition"))
            sd = get(sd_overrides, key, nothing)
            !isnothing(sd) && !isnothing(sd.dist) && throw(ArgumentError(
                "Student-t `|$(plan.id)|` block (its per-level mixing has no S2Z form)"))
            append!(scale_priors, isnothing(sd) ? fill(nothing, length(plan.columns)) : sd.sd_prior)
            push!(claimed, key)
        end
        # The scale priors exact totals take (`_sb_total_scale_prior`): both
        # emit `tau` through the same positive vector prior.
        for (prior, id) in zip(scale_priors, column_ids)
            isnothing(prior) || _sb_total_scale_prior(prior) || throw(ArgumentError(
                "its $(isnothing(id) ? "random-effect" : "`sd(:, $id)`") scale prior " *
                "`$prior` is not supported (supported: $_SB_TOTAL_SCALE_SUPPORTED)"))
        end
        weights = _s2z_resolve_rho(rho, J, K, group; coordinates)
        return (; target, group, columns, design, B, prior_info, scale_priors,
                absorbed, remaining, weights, Z, coordinates, claimed, column_ids,
                remaining_priors=all_priors[remaining],
                indices=first(plans).indices, levels=first(plans).levels)
    catch err
        err isa ArgumentError || rethrow()
        label = isnothing(group) ? "predictor `$target`" :
            "group `$group` of predictor `$target`"
        throw(ArgumentError("sbimpl: S2Z is unavailable for $label: $(err.msg); " *
              "requires one independent Gaussian block of that grouping with J >= 2, " *
              "fully matched population design and supported priors"))
    end
end

# The predictors carrying a grouping in `requested` that no observed likelihood
# reaches (for example, their response is omitted). StanBlocks draws such a
# block in generated quantities, so S2Z has nothing to reparameterise and the
# block stays conventional. A predictor that a bound top-level likelihood reads
# (`target_obs` holds bound observations only) is reached. Every other
# candidate, such as one read in a `@plate for` cell or only by an omitted
# response, is settled by StanBlocks' placement in the ordinary program
# `probe()` builds, as for shared `|ID|` margins (`_sb_marginal_id_probe`).
function _sb_s2z_generated_predictors(probe, prepared, requested)
    context = prepared.context
    planned = Set(p.name for p in prepared.predictors)
    unsettled = unique(d.predictor for d in context.group_declarations
                       if d.predictor in planned && _s2z_declaration_group(d) in requested &&
                          !haskey(context.target_obs, d.predictor))
    isempty(unsettled) && return Set{Symbol}()
    kinds = _traced_output_kinds(probe())
    Set{Symbol}(filter(unsettled) do predictor
        kind = get(kinds, predictor, nothing)
        kind in (:transformed_parameter, :generated_quantity) || error(
            "sbimpl: S2Z placement probe: predictor `$predictor` has descriptor " *
            "kind `$kind`; expected a transformed parameter or generated quantity")
        kind === :generated_quantity
    end)
end

Base.@nospecializeinfer function _sb_plan_s2zs(@nospecialize(brmi), prepared, overrides, selection, rho;
                       buckets=Dict(), sd_overrides=Dict(), ranef_r2d2_overrides=Dict(),
                       cv_groups, centered_groups, coordinates::Symbol=:contrasts,
                       generated=Set{Symbol}())
    coordinates in (:contrasts, :groups) || throw(ArgumentError(
        "s2z_coordinates must be :contrasts or :groups, got $(repr(coordinates))"))
    selection isa Symbol || selection isa Tuple || selection isa AbstractVector ||
        selection isa AbstractSet ||
        throw(ArgumentError("s2z_groups must be a grouping-factor name or a collection (empty disables S2Z)"))
    requested = Set(selection isa Symbol ? (selection,) : selection)
    isempty(requested) && return Dict{Symbol,Any}()
    if coordinates === :groups
        msg = "sbimpl: `s2z_coordinates=:groups` is deprecated: per-group S2Z " *
              "coordinates are unrequested and unvalidated, pending further " *
              "research; they keep working, but prefer the default `:contrasts`."
        @warn msg maxlog=1 _id=:sbimpl_s2z_coordinates_groups
    end
    with_block = Set(d.predictor for d in prepared.context.group_declarations
                     if _s2z_declaration_group(d) in requested)
    _s2z_check_predictor_rho(rho, with_block, setdiff(with_block, generated))
    out = Dict{Symbol,Any}()
    for predictor in prepared.predictors
        predictor.name in generated && continue
        plan = _sb_s2z_plan(brmi, prepared, predictor, overrides,
                            _s2z_predictor_rho(rho, predictor.name), requested;
                            buckets, sd_overrides, ranef_r2d2_overrides,
                            cv_groups, centered_groups, coordinates)
        isnothing(plan) && continue
        out[predictor.name] = plan
    end
    # A grouping that only generated blocks carry is satisfied: none of its
    # blocks is sampled, so none needs S2Z.
    unsampled = Set(_s2z_declaration_group(d) for d in prepared.context.group_declarations
                    if d.predictor in generated)
    missing = setdiff(requested, Set(p.group for p in values(out)), unsampled)
    isempty(missing) || throw(ArgumentError(
        "S2Z requested for group(s) $(join(sort!(collect(missing)), ", ")) with no " *
        "eligible predictor; requires one independent Gaussian block of that " *
        "grouping, matched population design and supported priors"))
    out
end


function _s2z_coordinates(model, block, names)
    pos = Dict(String(n) => i for (i, n) in enumerate(names))
    lookup(n) = get(pos, n) do
        throw(ArgumentError("S2Z model expects unconstrained coordinate `$n`"))
    end
    J = model.data[block.group_count]
    K = length(block.columns)
    # One row per free contrast, or per group for `s2z_coordinates=:groups`.
    rows = block.coordinates === :groups ? J : J - 1
    contrasts = [lookup("$(block.binding).$r.$k") for r in 1:rows, k in 1:K]
    theta = [lookup("$(block.population).$p") for p in 1:length(block.population_columns)]
    scales = [lookup("$(block.scales).$k") for k in 1:K]
    (; contrasts, theta, scales)
end

function _s2z_conditional(block, coordinates, draw)
    J, K = size(block.rho)
    tau = exp.(draw[coordinates.scales])
    theta = draw[coordinates.theta]
    prior_var = tau .^ 2 ./ J
    proper = findall(>(0), block.precision)
    if isempty(proper)
        return (; mean=zeros(Float64, K),
                factor=cholesky(Diagonal(copy(prior_var))),
                sd=tau, theta)
    end
    B1 = block.B[proper, :]
    C = Diagonal(inv.(block.precision[proper])) + B1 * Diagonal(prior_var) * B1'
    factor = cholesky(Symmetric(C))
    gain = (Diagonal(prior_var) * B1') / factor
    mean = gain * (theta[proper] - block.location[proper])
    (; mean, factor, gain, B1, prior_var, sd=tau, theta)
end

# Zero-sum deviations of coefficient `k` from its sampled coordinates: Sean's
# partial map over Helmert contrasts, or the centered group coordinates.
function _s2z_block_deviations(block, values, tau, k)
    block.coordinates === :groups || return _s2z_partial_forward(
        _s2z_helmert_mul(values), tau, view(block.rho, :, k))
    w = values .* exp.(-view(block.rho, :, k) .* log(tau))
    tau .* (w .- sum(w) / length(w))
end

# The inverse of `_s2z_block_deviations`: the coordinates of coefficient `k`
# whose zero-sum deviations are `r`. Group coordinates keep the mean of `w`,
# the one direction the deviations leave free, at that of `current`.
function _s2z_block_coordinates(block, r, tau, k, current)
    rho = view(block.rho, :, k)
    block.coordinates === :groups ||
        return _s2z_helmert_transpose_mul(_s2z_partial_inverse(r, tau, rho))
    scale = exp.(rho .* log(tau))
    w = current ./ scale
    (r ./ tau .+ sum(w) / length(w)) .* scale
end

"""
    recover_s2z_draws(model, draws, unc_names; rng=Random.default_rng())

Draw the omitted block means conditional on each saved S2Z draw and recover
the original population coefficients (`beta = theta - B*m`) and group effects
(`b = r + m`). Returns one record per predictor with `population`, `means`,
`deviations` and `effects` arrays. Input draws must be in the compiled model's
coordinate frame.
"""
function recover_s2z_draws(model, draws::AbstractMatrix, names;
                           rng::Random.AbstractRNG=Random.default_rng())
    size(draws, 2) == length(names) || throw(DimensionMismatch("draws and names disagree"))
    out = Dict{Symbol,NamedTuple}()
    for block in s2z_effect_blocks(model)
        coordinates = _s2z_coordinates(model, block, names)
        n, (J, K) = size(draws, 1), size(block.rho)
        P = length(block.population_columns)
        population = Matrix{Float64}(undef, n, P)
        means = Matrix{Float64}(undef, n, K)
        deviations = Array{Float64}(undef, n, J, K)
        effects = similar(deviations)
        for i in 1:n
            row = view(draws, i, :)
            conditional = _s2z_conditional(block, coordinates, row)
            tau = conditional.sd
            for k in 1:K
                deviations[i, :, k] = _s2z_block_deviations(block,
                    Vector{Float64}(row[coordinates.contrasts[:, k]]), tau[k], k)
            end
            m = if hasproperty(conditional, :gain)
                cov = Diagonal(conditional.prior_var) -
                      conditional.gain * conditional.B1 * Diagonal(conditional.prior_var)
                conditional.mean + cholesky(Symmetric(cov)).L * randn(rng, K)
            else
                conditional.mean + conditional.factor.L * randn(rng, K)
            end
            means[i, :] = m
            population[i, :] = conditional.theta - block.B * m
            for k in 1:K
                effects[i, :, k] = deviations[i, :, k] .+ m[k]
            end
        end
        out[block.predictor] = (; population, means, deviations, effects,
            population_columns=block.population_columns, columns=block.columns)
    end
    out
end
